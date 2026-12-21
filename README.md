# TargetScout

**Automated multi-agent therapeutic target identification from public biological databases.**

TargetScout queries Open Targets, PHAROS, DepMap, and PubMed, normalizes their outputs into one evidence schema, computes a weighted composite score, and produces a traceable plain-English explanation. What is in the repo:

- **LangGraph pipeline** with a planner and a reflection loop: `resolve → plan → collect → score → reflect → (collect again | explain)`. The planner picks which sources to query and `reflect` can ask for up to two extra collection rounds. With no LLM configured, a deterministic fallback runs the same pipeline.
- **MCP server** (`score_target`, `compare_targets`) for Claude Desktop, Claude Code and other MCP clients.
- **FastAPI backend** with a server-sent-events stream of the run (`/api/analyze/stream`), plus compare, cached results and eval-report endpoints.
- **React UI** (Vite, TypeScript, Tailwind): Analyze, Compare and Evals screens.
- **Offline golden evals** (14 cases, MLflow) and **CI** (ruff, mypy `--strict`, pytest with coverage, the offline evals) on Python 3.11 and 3.12.

The CLI is the quickest way to see it:

```bash
python run.py BRCA1
```

```
Gene:        BRCA1
Ensembl ID:  ENSG00000012048

AGGREGATE SCORE:  0.683   [HIGH]

  Open Targets  ████████████████████  0.958
  PHAROS        ██████████████░░░░░░  0.700
  DepMap        █████░░░░░░░░░░░░░░░  0.258
  PubMed        █████████████████░░░  0.874

ASSESSMENT:
  BRCA1 is a high-confidence therapeutic target (aggregate score: 0.683),
  supported primarily by Open Targets evidence, with limited DepMap signal.

SUPPORTING EVIDENCE:
  • Genetic association: breast cancer (Open Targets score: 0.839)
  • Associated with 10 diseases including breast cancer, ovarian cancer, Fanconi anemia
  • PHAROS level Tchem — 4 ligands, 0 approved drugs
  • Dependent in 509/1186 cancer cell lines (42.9%)
  • 23,380 PubMed publications
```

---

## Quickstart

```bash
git clone https://github.com/psyuktha/target-scout.git && cd target-scout
python -m venv venv && source venv/bin/activate
pip install -r requirements-dev.txt

make test          # offline test suite with coverage: no network, no API key
make eval          # offline golden evals (recorded fixtures + scripted mock LLM)
make api           # FastAPI on http://127.0.0.1:8000 (serves ui/dist if you ran `make ui-build`)
make dev           # API + React dev server (http://localhost:5173) together, mock LLM
                   # if port 8000 is busy: make dev API_PORT=8001
```

`make dev` needs Node (it runs `npm ci` in `ui/` the first time). It defaults to `LLM_PROVIDER=mock`, a scripted offline stand-in, and works with live data sources; add `DATA_MODE=fixtures` to work fully offline on the recorded genes.

**MCP server** (stdio), for an MCP client config:

```bash
python -m agent4target.mcp_server
```

Copy `.env.example` to `.env` for optional settings (LLM provider, MLflow). `.env` is loaded automatically and is git-ignored.

> **Live Gemini runs are not yet verified.** `LLM_PROVIDER=google_genai` is implemented and unit-tested, but a successful end-to-end live run has not been recorded. Everything above, and every test and eval, uses the mock LLM or no LLM.

## What the evals are (and are not)

`evals/golden.jsonl` and `python evals/run_evals.py --offline` are **regression and reliability checks**: they confirm the pipeline still produces the expected confidence tier and score band for recorded genes, queries the sources it needs, handles an invalid symbol, and that every number in an explanation appears in the evidence. They run on frozen fixtures from public databases with a scripted LLM. They say nothing about **clinical validity**: a HIGH tier is a ranking of public evidence, not a claim that a target will work in patients. Golden expectations are snapshots of the pipeline's own output, so a passing run shows stability, not correctness of the science.

## Known issues

- **`n_papers_analyzed` is 0 in `literature_evidence`** while that evidence's `metadata.openalex_papers_analyzed` records how many papers were analysed (10 in `tests/fixtures/egfr_evidence.json`). Cosmetic: the scoring uses `n_publications`, not this field. The field is left as it is, and the UI does not display it; it shows `n_publications` instead.

---

## Table of Contents

- [Quickstart](#quickstart)
- [What the evals are](#what-the-evals-are-and-are-not)
- [Known issues](#known-issues)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [CLI Reference](#cli-reference)
- [How It Works](#how-it-works)
- [Scoring Formula](#scoring-formula)
- [Output Format](#output-format)
- [Project Structure](#project-structure)
- [Adding a New Agent](#adding-a-new-agent)
- [Running Tests](#running-tests)

---

## Installation

**Requirements:** Python 3.11 or higher.

```bash
# Clone the repository
git clone https://github.com/psyuktha/target-scout.git
cd target-scout

# Create a virtual environment
python -m venv venv
source venv/bin/activate      # macOS/Linux
venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt
```

Dependencies are listed in `requirements.txt` (`requirements-dev.txt` adds the test and lint tools). No API keys are required: all four data sources are public. A Google API key is only needed for the optional Gemini provider.

---

## Quick Start

**Single gene:**
```bash
python run.py BRCA1
```

**Multiple genes — ranked by score:**
```bash
python run.py BRCA1 KRAS EGFR TP53
```

**Save to a specific file:**
```bash
python run.py BRCA1 --output results/brca1.json
```

**Suppress logs, just save JSON:**
```bash
python run.py BRCA1 --quiet --json-only
```

**Visualize the pipeline DAG:**
```bash
python run.py --graph
```

Results are auto-saved to `results/` as `{gene}_evidence.json` (use `--out-dir` to change the folder, or `--no-save` to write nothing). `results/` is git-ignored.

---

## CLI Reference

| Argument | Type | Description |
|---|---|---|
| `genes` | positional | One or more gene symbols (e.g. `BRCA1 KRAS EGFR`) |
| `--output / -o` | path | File path for single gene or directory for multiple |
| `--quiet / -q` | flag | Suppress progress logs, show only final results |
| `--json-only` | flag | Skip terminal summary, only save JSON |
| `--no-save` | flag | Do not write any result files |
| `--out-dir` | path | Directory for auto-named result files (default: `results/`) |
| `--no-llm` | flag | Deterministic pipeline only: no LLM planning, review or explanation |
| `--max-concurrent` | int | Max genes processed simultaneously in batch mode (default: 3) |
| `--graph` | flag | Print LangGraph pipeline DAG as Mermaid diagram and exit |

**Examples:**

```bash
# Batch with custom concurrency
python run.py BRCA1 KRAS EGFR TP53 MYC EGFR --max-concurrent 5

# Save all results to a directory
python run.py BRCA1 KRAS EGFR --output results/

# Just the JSON, no terminal output
python run.py KRAS --json-only --output results/kras.json

# View the pipeline graph, paste output into mermaid.live
python run.py --graph
```

---

## How It Works

The pipeline is a LangGraph graph. Each node receives the full pipeline state and returns only the fields it modifies.

```
resolve → plan → collect → score → reflect ─┬─ accept → explain → END
                    ↑                       │
                    └───── retry (max 2) ───┘
```

`plan` and `reflect` call the LLM when one is configured and fall back to "query every source" and "accept" when not (or when the call fails). The remaining nodes are deterministic.

**`resolve`** — Calls MyGene.info once to convert the gene symbol to an Ensembl ID (required by Open Targets) and other identifiers. Stores the result in `PipelineState`. A definitive miss (no gene with that exact symbol) stops the run with `gene_not_found`; if MyGene is merely unreachable, the Ensembl ID is `None`, Open Targets is skipped and the other three agents continue with a warning.

**`collect`** — Runs all four evidence agents simultaneously via `asyncio.gather`. Each agent is wrapped to return `None` on failure so one unavailable database never blocks the others. The four agents are:

| Agent | Database | Input | What it fetches |
|---|---|---|---|
| `OpenTargetsAgent` | Open Targets Platform | Ensembl ID | Disease associations, genetic evidence scores |
| `PharosAgent` | PHAROS (NIH IDG) | Gene symbol | Target development level, drug and ligand counts |
| `DepMapAgent` | DepMap Portal | Gene symbol | CRISPR dependency across cancer cell lines |
| `PubMedAgent` | PubMed + OpenAlex | Gene symbol | Publication count, concept tags, cancer types |

**`score`** — `ScoringAgent` computes a weighted average of all available source scores. Weights are renormalized automatically when any source is missing so a gene absent from one database is not penalized relative to genes with complete data.

**`plan` / `reflect`** — The LLM picks which sources to query and, after scoring, either accepts the evidence or asks for another round on specific sources (capped at two extra rounds).

**`explain`** — `ExplanationAgent` generates a `StructuredExplanation` deterministically from the scored bundle; every sentence maps to a numeric field. When an LLM is configured it may reword the explanation, and a grounding check rejects any number that is not in the evidence bundle.

---

## Scoring Formula

Each source produces a normalized score in [0.0, 1.0]. The aggregate is a weighted average:

| Source | Weight | Score Formula |
|---|---|---|
| Open Targets | 35% | `best_disease_score + min(0.15, log1p(n_diseases)/log1p(20) * 0.15)` |
| DepMap | 30% | `0.6 × dep_fraction + 0.4 × sel_fraction − 0.25 × common_essential` |
| PHAROS | 20% | `TDL_base + min(0.08, n_drugs × 0.02) + min(0.05, n_diseases × 0.002)` |
| PubMed | 15% | `log1p(n_publications) / log1p(100_000)` |

**TDL base scores:** `Tclin=1.0`, `Tchem=0.7`, `Tbio=0.4`, `Tdark=0.1`

**Confidence tiers:**

| Score | Tier |
|---|---|
| ≥ 0.65 | HIGH |
| ≥ 0.35 | MEDIUM |
| < 0.35 | LOW |

**Weight renormalization:** If any source is unavailable, its weight is redistributed proportionally across the remaining sources so scores remain comparable regardless of data completeness.

---

## Output Format

Every run saves a JSON `EvidenceBundle` to `results/`. Key fields:

```jsonc
{
  "target_symbol": "BRCA1",
  "target_ensembl_id": "ENSG00000012048",

  // Raw evidence from each source
  "genetic_evidence": {
    "score": 0.9576,           // normalized [0,1]
    "raw_value": 0.8394,       // original API value before normalization
    "top_disease_name": "breast cancer",
    "top_disease_score": 0.8394,
    "n_diseases": 10,
    "all_associations": [...]  // all disease associations returned
  },
  "druggability_evidence": {
    "score": 0.700,
    "development_level": "Tchem",
    "n_drugs": 0,
    "n_ligands": 4
  },
  "dependency_evidence": {
    "score": 0.258,
    "n_dependent_lines": 509,
    "n_total_lines": 1186,
    "dependency_fraction": 0.4292,
    "is_common_essential": false
  },
  "literature_evidence": {
    "score": 0.874,
    "n_publications": 23380,
    "top_concepts": ["Breast cancer", "Ovarian cancer", "Mutation"],
    "cancer_types_mentioned": ["Breast cancer", "Ovarian cancer"]
  },

  // Computed by ScoringAgent
  "aggregate_score": 0.683,
  "score_breakdown": {
    "genetic_evidence": 0.9576,
    "druggability_evidence": 0.700,
    "dependency_evidence": 0.258,
    "literature_evidence": 0.874
  },

  // Generated by ExplanationAgent
  "explanation": {
    "overall_assessment": "...",
    "confidence_level": "high",
    "score_rationale": { "open_targets": "...", "pharos": "...", ... },
    "supporting_evidence": ["...", "..."],
    "caveats": ["..."],
    "diseases_summary": "..."
  },

  "status": "done",
  "errors": []
}
```

---

## Project Structure

```
target-scout/
├── run.py                       # CLI entry point
├── Makefile                     # make test | eval | api | dev | ui-build | lint | typecheck
├── agent4target/
│   ├── orchestrator.py          # LangGraph StateGraph (resolve, plan, collect, score, reflect, explain)
│   ├── planner.py, reflect.py   # LLM planner and reflection loop, with deterministic fallbacks
│   ├── llm.py                   # provider setup, timeouts, retries, 429/503 back-off, MockLLM
│   ├── service.py               # analyze_gene / compare_genes: the one path CLI, API and MCP share
│   ├── api.py                   # FastAPI app and SSE stream; serves ui/dist
│   ├── mcp_server.py            # MCP tools
│   ├── schemas.py, scoring_agent.py, explanation_agent.py, grounding.py
│   ├── fixtures.py, tracing.py, events.py, symbols.py, sources.py, state.py, env.py, base_agent.py
│   └── agents/                  # opentargets.py, pharos.py, depmap.py, pubmed.py
├── evals/                       # golden.jsonl, scorers.py, run_evals.py, judges.py, report.json
├── tests/                       # offline suite; fixtures/ holds recorded gene bundles
├── ui/                          # React + Vite + TypeScript + Tailwind
└── .github/workflows/ci.yml
```

---

## Adding a New Agent

The architecture is designed so that adding a new data source requires changes in exactly three places and nothing else.

**Step 1 — Create the evidence class in `schemas.py`:**

```python
class StructuralEvidence(EvidenceItem):
    source: EvidenceSource = EvidenceSource.UNIPROT
    evidence_type: EvidenceType = EvidenceType.PROTEIN_FUNCTION

    uniprot_id: str
    protein_length: int
    subcellular_location: list[str]
    is_reviewed: bool           # True = Swiss-Prot quality
```

**Step 2 — Implement the agent:**

```python
# agent4target/agents/uniprot.py

from ..base_agent import BaseAgent
from ..schemas import StructuralEvidence

class UniProtAgent(BaseAgent[StructuralEvidence]):
    name = "uniprot"
    BASE_URL = "https://rest.uniprot.org"

    async def collect(self, target_symbol: str, **kwargs) -> StructuralEvidence | None:
        try:
            data = await self._get(
                "/uniprotkb/search",
                params={
                    "query": f"gene:{target_symbol} AND organism_id:9606",
                    "fields": "accession,sequence,subcellular_location,reviewed",
                    "format": "json",
                    "size": 1,
                }
            )
            result = data["results"][0]
            length = result["sequence"]["length"]

            # normalize: shorter proteins are easier to drug
            score = self.clamp(1.0 - (length / 5000))

            return StructuralEvidence(
                uniprot_id=result["primaryAccession"],
                protein_length=length,
                subcellular_location=[...],
                is_reviewed=result["entryType"] == "UniProtKB reviewed (Swiss-Prot)",
                score=score,
                raw_value=float(length),
            )
        except Exception as e:
            logger.error(f"[UniProt] Failed for {target_symbol}: {e}")
            return None
```

**Step 3 — Register in the orchestrator and scorer:**

In `orchestrator.py`, add a wrapper inside `collect_node`:

```python
async def run_uniprot():
    try:
        async with UniProtAgent() as agent:
            return await agent.collect(target_symbol=gene_symbol)
    except Exception as e:
        bundle.errors.append(f"UniProt error: {e}")
        return None
```

Add it to the `asyncio.gather` call and assign the result to `bundle.structural_evidence`.

In `scoring_agent.py`, add the weight:

```python
DEFAULT_WEIGHTS = {
    "genetic_evidence":      0.30,
    "druggability_evidence": 0.17,
    "dependency_evidence":   0.26,
    "literature_evidence":   0.13,
    "structural_evidence":   0.14,   # new
}
```

That is all. The renormalization logic, the ExplanationAgent, the CLI, and the JSON output all handle the new source automatically.

---

## Running Tests

```bash
make test                                # whole suite with coverage (offline)
pytest tests/test_scoring.py -v          # a single file
make eval                                # offline golden evals -> evals/report.json
make lint && make typecheck              # ruff and mypy --strict
npm --prefix ui test                     # UI unit tests (vitest)
```

Tests never use the network or an API key; a socket guard fails any test that tries. They use recorded bundles in `tests/fixtures/`. To record fresh fixtures (needs network; never edit fixture values by hand):

```bash
python tests/record_fixtures.py BRAF PTEN
python tests/record_fixtures.py EGFR --force    # re-record an existing one
```

## License

MIT License. See `LICENSE` for details.

## Acknowledgements

Data provided by [Open Targets Platform](https://platform.opentargets.org), [PHAROS](https://pharos.nih.gov), [DepMap Portal](https://depmap.org), [PubMed](https://pubmed.ncbi.nlm.nih.gov), and [OpenAlex](https://openalex.org). All sources are publicly accessible and free to use for research.
