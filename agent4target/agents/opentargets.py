from __future__ import annotations

import logging
import math
from typing import Any

from ..base_agent import BaseAgent
from ..schemas import DiseaseAssociation, GeneticEvidence

logger = logging.getLogger(__name__)

ASSOCIATION_QUERY = """
query TopDiseaseAssociations($ensemblId: String!) {
  target(ensemblId: $ensemblId) {
    id
    approvedSymbol

    associatedDiseases(
      orderByScore: "score"
      page: { index: 0, size: 10 }
    ) {
      rows {
        disease {
          id
          name
        }
        score

        datatypeScores {
          id
          score
        }
      }
    }
  }
}
"""


class OpenTargetsAgent(BaseAgent[GeneticEvidence]):
    """
    Fetches genetic association evidence from Open Targets Platform.

    Requires Ensembl ID (not gene symbol).
    MyGene.info resolves symbol → Ensembl ID before this agent runs.

    Score formula:
        best_score    = rows[0].score  (highest-scoring disease)
        n             = len(rows)      (number of diseases found)
        breadth_bonus = min(0.15, log1p(n) / log1p(20) * 0.15)
        final_score   = clamp(best_score + breadth_bonus)

    The breadth bonus rewards genes linked to many diseases but caps
    the bonus at +0.15 so it never dominates the score.
    """

    name     = "open_targets"
    BASE_URL = "https://api.platform.opentargets.org"

    async def collect(
        self,
        target_symbol: str,
        ensembl_id:    str = "",
        disease_id:    str = "EFO_0000616",  # kept for interface compatibility
        **kwargs: Any,
    ) -> GeneticEvidence | None:
        """
        Fetch genetic association evidence for a gene.

        Args:
            target_symbol: e.g. "BRCA1" (logging only)
            ensembl_id:    e.g. "ENSG00000012048" (required by API)
            disease_id:    unused — we now fetch all diseases

        Returns:
            GeneticEvidence with top disease info + all associations.
            None if no data found or API failed.
        """
        if not ensembl_id:
            logger.warning(f"[OpenTargets] No Ensembl ID for {target_symbol} — skipping")
            return None

        payload = {
            "query":     ASSOCIATION_QUERY,
            "variables": {"ensemblId": ensembl_id},
        }

        try:
            data = await self._post("/api/v4/graphql", payload)

            target_data = data.get("data", {}).get("target")

            if not target_data:
                logger.info(
                    f"[OpenTargets] No target data for "
                    f"{target_symbol} ({ensembl_id})"
                )
                return None

            rows = (
                target_data
                .get("associatedDiseases", {})
                .get("rows", [])
            )

            if not rows:
                logger.info(
                    f"[OpenTargets] No disease associations for "
                    f"{target_symbol}"
                )
                return None

            associations: list[DiseaseAssociation] = []

            for row in rows:
                genetic_sub = next(
                    (
                        d["score"]
                        for d in row.get("datatypeScores", [])
                        if "genetic" in d.get("componentId", "").lower()
                    ),
                    None,
                )

                associations.append(DiseaseAssociation(
                    disease_id=row["disease"]["id"],
                    disease_name=row["disease"]["name"],
                    score=row["score"],
                    genetic_sub_score=genetic_sub,
                ))

            best_score    = associations[0].score
            n             = len(associations)

            breadth_bonus = min(
                0.15,
                math.log1p(n) / math.log1p(20) * 0.15
            )

            final_score = self.clamp(best_score + breadth_bonus)

            logger.info(
                f"[OpenTargets] {target_symbol}: best={best_score:.3f}, "
                f"n_diseases={n}, breadth_bonus={breadth_bonus:.3f}, "
                f"final={final_score:.3f}"
            )

            return GeneticEvidence(
                top_disease_id=associations[0].disease_id,
                top_disease_name=associations[0].disease_name,
                top_disease_score=best_score,
                all_associations=associations,
                n_diseases=n,
                score=final_score,
                raw_value=best_score,
                metadata={
                    "ensembl_id":      ensembl_id,
                    "breadth_bonus":   round(breadth_bonus, 4),
                    "symbol_verified": target_data.get("approvedSymbol"),
                },
            )

        except Exception as e:
            logger.error(f"[OpenTargets] Failed for {target_symbol}: {e}")
            return None
