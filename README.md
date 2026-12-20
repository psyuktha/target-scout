# TargetScout

**Automated multi-agent therapeutic target identification from public biological databases.**

TargetScout queries Open Targets, PHAROS, DepMap, and PubMed in parallel, normalizes their heterogeneous outputs into a unified evidence schema, computes a weighted composite score, and generates a traceable plain-English explanation — all from a single command.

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

## Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [CLI Reference](#cli-reference)
- [How It Works](#how-it-works)
- [Scoring Formula](#scoring-formula)
- [Output Format](#output-format)
- [Project Structure](#project-structure)
- [Adding a New Agent](#adding-a-new-agent)
- [Running Tests](#running-tests)
- [Benchmarks](#benchmarks)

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

**Dependencies:**

```
httpx>=0.27.0       # async HTTP client
pydantic>=2.0.0     # data validation and schemas
pandas>=2.0.0       # DepMap CSV processing
langgraph>=0.2.0    # pipeline orchestration
```

No API keys are required. All four data sources are publicly accessible.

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
| `--no-llm` | flag | Deterministic pipeline only (currently the only mode) |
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

The pipeline is a four-node LangGraph DAG. Each node is a pure function that receives the full pipeline state and returns only the fields it modifies.

```
resolve → collect → score → explain → END
```

**`resolve`** — Calls MyGene.info once to convert the gene symbol to an Ensembl ID (required by Open Targets) and other identifiers. Stores the result in `PipelineState`. If resolution fails, the Ensembl ID is `None` and Open Targets is skipped — the other three agents continue.

**`collect`** — Runs all four evidence agents simultaneously via `asyncio.gather`. Each agent is wrapped to return `None` on failure so one unavailable database never blocks the others. The four agents are:

| Agent | Database | Input | What it fetches |
|---|---|---|---|
| `OpenTargetsAgent` | Open Targets Platform | Ensembl ID | Disease associations, genetic evidence scores |
| `PharosAgent` | PHAROS (NIH IDG) | Gene symbol | Target development level, drug and ligand counts |
| `DepMapAgent` | DepMap Portal | Gene symbol | CRISPR dependency across cancer cell lines |
| `PubMedAgent` | PubMed + OpenAlex | Gene symbol | Publication count, concept tags, cancer types |

**`score`** — `ScoringAgent` computes a weighted average of all available source scores. Weights are renormalized automatically when any source is missing so a gene absent from one database is not penalized relative to genes with complete data.

**`explain`** — `ExplanationAgent` generates a `StructuredExplanation` deterministically from the scored bundle. Every sentence maps to a specific numeric field. No language model is used.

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
agent4target/
├── run.py                       # CLI entry point
├── requirements.txt
├── results/                     # JSON output (auto-created)
├── agent4target/
│   ├── __init__.py
│   ├── schemas.py               # 7 Pydantic data classes
│   ├── base_agent.py            # Abstract base: HTTP, retry, clamp()
│   ├── scoring_agent.py         # Weighted aggregation
│   ├── explanation_agent.py     # Deterministic rationale
│   ├── orchestrator.py          # LangGraph StateGraph DAG
│   └── agents/
│       ├── __init__.py
│       ├── opentargets.py       # Open Targets GraphQL
│       ├── pharos.py            # PHAROS GraphQL
│       ├── depmap.py            # DepMap CSV cache
│       └── pubmed.py            # PubMed E-utilities + OpenAlex
└── tests/
    ├── test_schemas.py
    ├── test_agents.py
    ├── test_scoring.py
    ├── test_explanation.py
    └── fixtures/                # Recorded API responses for unit tests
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
# Unit tests only (uses recorded fixtures, no live API calls)
pytest tests/ -v

# Include integration tests (hits live APIs, slower)
pytest tests/ -v --run-integration

# Single agent
pytest tests/test_agents.py::test_opentargets -v

# Coverage report
pytest tests/ --cov=agent4target --cov-report=term-missing
```

Unit tests use recorded API responses stored in `tests/fixtures/`. To record fresh fixtures after an API schema change:

```bash
python tests/record_fixtures.py BRCA1
```
## License

MIT License. See `LICENSE` for details.

## Acknowledgements

Data provided by [Open Targets Platform](https://platform.opentargets.org), [PHAROS](https://pharos.nih.gov), [DepMap Portal](https://depmap.org), [PubMed](https://pubmed.ncbi.nlm.nih.gov), and [OpenAlex](https://openalex.org). All sources are publicly accessible and free to use for research.
