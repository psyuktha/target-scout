# Single entry point for Agent4Target pipeline.
#
# Usage:
#   python run.py BRCA1
#   python run.py BRCA1 --no-llm --no-save        # print only, write nothing
#   python run.py BRCA1 --out-dir /tmp/runs       # auto-named file in another folder
#   python run.py BRCA1 KRAS EGFR TP53
#   python run.py BRCA1 --output results/brca1.json
#   python run.py BRCA1 KRAS --output results/ --quiet

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agent4target.env import load_env

load_env()  # .env, without overriding real environment variables

from agent4target.orchestrator import Orchestrator
from agent4target.schemas import EvidenceBundle
from agent4target.service import InvalidInputError, NoFixtureError, analyze_many


def setup_logging(quiet: bool = False) -> None:
    level = logging.WARNING if quiet else logging.INFO
    logging.basicConfig(
        format="%(asctime)s  %(levelname)-8s  %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        level=level,
    )


def print_bundle_summary(bundle: EvidenceBundle) -> None:
    """Print a clean human-readable summary of one bundle."""
    sep = "─" * 60

    print(f"\n{sep}")
    print(f"  Gene:        {bundle.target_symbol}")
    print(f"  Ensembl ID:  {bundle.target_ensembl_id or 'not resolved'}")
    print(f"  Status:      {bundle.status.value}")
    print(sep)

    print(f"\n  AGGREGATE SCORE:  {bundle.aggregate_score:.3f}"
          if bundle.aggregate_score is not None
          else "\n  AGGREGATE SCORE:  not computed")

    if bundle.scoring_result:
        print("\n  SCORING RESULT:")
        print(json.dumps(bundle.scoring_result, indent=4))

    breakdown = {k: v for k, v in bundle.score_breakdown.items()
                 if not k.startswith("_")}
    if breakdown:
        print("  Score breakdown:")
        labels = {
            "genetic_evidence":      "  Open Targets",
            "druggability_evidence": "  PHAROS       ",
            "dependency_evidence":   "  DepMap       ",
            "literature_evidence":   "  PubMed       ",
        }
        for slot, score in breakdown.items():
            label = labels.get(slot, f"  {slot}")
            bar_len = int(score * 20)
            bar = "█" * bar_len + "░" * (20 - bar_len)
            print(f"    {label}  {bar}  {score:.3f}")

    if bundle.explanation:
        exp = bundle.explanation
        print(f"\n  CONFIDENCE:  {exp.confidence_level.value.upper()}")
        print("\n  ASSESSMENT:")
        print(f"    {exp.overall_assessment}")

        if exp.supporting_evidence:
            print("\n  SUPPORTING EVIDENCE:")
            for fact in exp.supporting_evidence:
                print(f"    • {fact}")

        if exp.diseases_summary:
            print("\n  DISEASES:")
            print(f"    {exp.diseases_summary}")

        if exp.caveats:
            print("\n  CAVEATS:")
            for caveat in exp.caveats:
                # Wrap long caveats
                words = caveat.split()
                line = "    ⚠ "
                for word in words:
                    if len(line) + len(word) > 72:
                        print(line)
                        line = "      " + word + " "
                    else:
                        line += word + " "
                if line.strip():
                    print(line)

    agent = (bundle.metadata or {}).get("agent")
    if agent:
        llm = agent["llm"]
        reflection = agent.get("reflection", {})
        print("\n  AGENT:")
        print(f"    LLM:          {llm['provider']} / {llm['model']}" if llm
              else "    LLM:          none available (deterministic fallback)")
        print(f"    Plan:         {', '.join(agent['plan'])}")
        if agent.get("plan_reason"):
            print(f"                  {agent['plan_reason']}")
        print(f"    Rounds:       {agent['rounds']}   last reflect: "
              f"{reflection.get('action', '?')} - {reflection.get('reason', '')}")
        print(f"    Explanation:  {agent['explanation_source']}")
        for fallback in agent.get("fallbacks", []):
            print(f"    fallback:     {fallback}")

    if bundle.errors:
        print("\n  PIPELINE WARNINGS:")
        for err in bundle.errors:
            print(f"    ! {err}")

    print(f"\n{sep}\n")


def save_bundle(bundle: EvidenceBundle, output_path: str) -> Path:
    """Save bundle to JSON. If output_path is a directory, auto-names the file."""
    path = Path(output_path)

    if path.is_dir() or output_path.endswith("/"):
        path.mkdir(parents=True, exist_ok=True)
        filename = f"{bundle.target_symbol.lower()}_evidence.json"
        filepath = path / filename
    else:
        filepath = path
        filepath.parent.mkdir(parents=True, exist_ok=True)

    with open(filepath, "w") as f:
        f.write(bundle.model_dump_json(indent=2))

    return filepath


async def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Agent4Target — therapeutic target evidence aggregator",
        epilog="Examples:\n"
               "  python run.py BRCA1\n"
               "  python run.py BRCA1 KRAS EGFR\n"
               "  python run.py BRCA1 --output results/brca1.json\n"
               "  python run.py BRCA1 KRAS --output results/ --quiet",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "genes",
        nargs="+",
        help="Gene symbol(s) to analyze (e.g. BRCA1 KRAS EGFR)",
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Output path. File path for single gene, directory for multiple.",
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress progress logs. Only show final results.",
    )
    parser.add_argument(
        "--json-only",
        action="store_true",
        help="Skip human-readable summary, just save JSON.",
    )
    parser.add_argument(
        "--out-dir",
        default="results",
        help="Directory for auto-named result files (default: results). "
             "Ignored when --output is given.",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not write any result files (nothing is written to results/).",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Deterministic pipeline only: no LLM planning, review or explanation, whatever "
             "LLM_PROVIDER says. Without this flag the LLM agent runs if one is configured, "
             "and otherwise falls back to the deterministic path.",
    )
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=3,
        help="Max genes to process simultaneously in batch mode (default: 3).",
    )

    parser.add_argument(
        "--graph",
        action="store_true",
        help="Print the LangGraph pipeline DAG as a Mermaid diagram and exit.",
    )

    args = parser.parse_args(argv)
    setup_logging(quiet=args.quiet)

    genes = [g.strip() for g in args.genes]  # canonical casing is applied by the service

    print(f"\nAgent4Target — analyzing {len(genes)} gene(s): {', '.join(genes)}")
    print("(This may take 10–30 seconds while fetching from 4 databases)\n")

    if args.graph:
        mermaid = Orchestrator().pipeline.get_graph().draw_mermaid()
        print("LangGraph pipeline DAG in Mermaid format:\n")
        print(mermaid)
        return 0

    try:
        bundles = await analyze_many(
            genes,
            use_llm=not args.no_llm,
            max_concurrent=args.max_concurrent,
            raise_not_found=False,  # the CLI warns and scores what it can, as before
        )
    except (InvalidInputError, NoFixtureError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2

    if not args.json_only:
        for bundle in bundles:
            print_bundle_summary(bundle)

    if not args.no_save:
        target = args.output or args.out_dir.rstrip("/") + "/"
        for bundle in bundles:
            saved_path = save_bundle(bundle, target)
            print(f"  Saved: {saved_path}")

    if len(bundles) > 1:
        print("\n  RANKING (best targets first):")
        print(f"  {'Rank':<6} {'Gene':<10} {'Score':<8} {'Confidence':<10} {'Sources'}")
        print(f"  {'─'*6} {'─'*10} {'─'*8} {'─'*10} {'─'*7}")
        for i, b in enumerate(bundles, 1):
            score_str = f"{b.aggregate_score:.3f}" if b.aggregate_score else "N/A"
            conf_str  = b.explanation.confidence_level.value if b.explanation else "N/A"
            sources   = f"{b.n_sources()}/4"
            print(f"  {i:<6} {b.target_symbol:<10} {score_str:<8} {conf_str:<10} {sources}")
        print()

    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
