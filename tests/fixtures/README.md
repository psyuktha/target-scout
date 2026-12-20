# Recorded fixtures

Evidence bundles recorded from the live APIs (Open Targets, PHAROS, DepMap, PubMed/OpenAlex).
Tests and evals read only from this folder; nothing writes here except a deliberate re-record.

| File | Evidence retrieved |
|---|---|
| brca1_evidence.json | 2026-03-25 |
| egfr_evidence.json  | 2026-03-25 |
| kras_evidence.json  | 2026-03-25 |
| tp53_evidence.json  | 2026-03-25 |

(Dates are the `retrieved_at` stamps inside each file.)

Rules:
- Never hand-edit fixture values. To refresh, re-run the pipeline against the live APIs on a
  machine with network access and replace the file wholesale; update the dates above in the same change.
- The stored `aggregate_score`, `score_breakdown`, `scoring_result` and `explanation` are outputs of the
  scoring code at recording time and may be stale (`egfr_evidence.json` predates the target classifier).
  Tests must re-score from the evidence slots, not compare against stored scores.
