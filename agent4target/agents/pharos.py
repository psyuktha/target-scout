from __future__ import annotations
import logging
from typing import Optional
from ..base_agent import BaseAgent
from ..schemas import DevelopmentLevel, DruggabilityEvidence

logger = logging.getLogger(__name__)

PHAROS_QUERY_TEMPLATE = """
{{
  target(q: {{sym: "{symbol}"}}) {{
    sym
    tdl
    name
    ligandCounts {{
      name
      value
    }}
    drugs: ligands(isdrug: true) {{
      name
      isdrug
      activities {{
        type
        value
        moa
      }}
    }}

  }}
}}
"""

LEVEL_BASE_SCORES: dict[str, float] = {
    "Tclin": 1.00,  # approved drug exists → maximum druggability confidence
    "Tchem": 0.70,  # chemicals known, drug-like activity shown
    "Tbio":  0.40,  # biology characterized but no chemical tools yet
    "Tdark": 0.10,  # essentially unknown — could be a hidden gem or nothing
}


class PharosAgent(BaseAgent[DruggabilityEvidence]):
    """
    Fetches target druggability evidence from PHAROS.

    Answers: "Has anyone tried to make a drug for this gene?"
    "How far along is drug development for this target?"

    Score formula:
        base = LEVEL_BASE_SCORES[tdl]
        drug_bonus    = min(0.08, n_drugs    × 0.02)   # capped at 0.08
        disease_bonus = min(0.05, n_diseases × 0.002)  # capped at 0.05
        final = clamp(base + drug_bonus + disease_bonus)

    The bonuses are small to prevent n_drugs from dominating —
    the TDL level is the primary signal.
    """

    name     = "pharos"
    BASE_URL = "https://pharos-api.ncats.io"

    async def collect(
        self,
        target_symbol: str,
        **kwargs,
    ) -> Optional[DruggabilityEvidence]:
        """
        Fetch druggability evidence for a gene from PHAROS.

        Args:
            target_symbol: Gene symbol, e.g. "BRCA1"

        Returns:
            DruggabilityEvidence with TDL, drug counts, and score.
            None if gene not found or API failed.
        """
        query = PHAROS_QUERY_TEMPLATE.format(symbol=target_symbol)

        try:
            data = await self._post("/graphql", {"query": query})
            if "errors" in data:
                logger.error(
                    f"[PHAROS] GraphQL errors for {target_symbol}: "
                    f"{data['errors']}"
                )
                return None

            target_data = data.get("data", {}).get("target")
            print(target_data)

            if not target_data:
                logger.info(f"[PHAROS] No data for {target_symbol}")
                return None

            raw_tdl = target_data.get("tdl", "Tdark")

            try:
                level = DevelopmentLevel(raw_tdl)
            except ValueError:
                logger.warning(
                    f"[PHAROS] Unknown TDL '{raw_tdl}' for {target_symbol}, "
                    f"defaulting to Tdark"
                )
                level = DevelopmentLevel.TDARK

            ligand_counts = target_data.get("ligandCounts", []) or []
            n_drugs   = self._extract_count(ligand_counts, "drug")
            n_ligands = self._extract_count(ligand_counts, "ligand")
            disease_counts = target_data.get("diseaseCounts", []) or []
            n_diseases = sum(
                item.get("value", 0)
                for item in disease_counts
                if item  # guard against None items in list
            )

            base_score    = LEVEL_BASE_SCORES.get(raw_tdl, 0.10)
            drug_bonus    = min(0.08, n_drugs    * 0.02)
            disease_bonus = min(0.05, n_diseases * 0.002)
            final_score   = self.clamp(base_score + drug_bonus + disease_bonus)

            logger.info(
                f"[PHAROS] {target_symbol}: level={raw_tdl}, "
                f"drugs={n_drugs}, ligands={n_ligands}, "
                f"diseases={n_diseases}, score={final_score:.3f}"
            )

            return DruggabilityEvidence(
                development_level=level,
                protein_name=target_data.get("name"),
                n_ligands=n_ligands,
                n_drugs=n_drugs,
                n_diseases=n_diseases,
                score=final_score,
                raw_value=base_score,  
                metadata={
                    "raw_tdl":       raw_tdl,
                    "drug_bonus":    round(drug_bonus, 4),
                    "disease_bonus": round(disease_bonus, 4),
                },
            )

        except Exception as e:
            logger.error(f"[PHAROS] Failed for {target_symbol}: {e}")
            return None

    def _extract_count(self, counts_list: list, name: str) -> int:
        """
        Find a count by name from PHAROS ligandCounts or diseaseCounts.

        PHAROS returns these as a list of {name, value} dicts.
        Example:
            [{"name": "Ligand", "value": 47},
             {"name": "drug",   "value": 4}]

        _extract_count(list, "Drugs") → 4
        _extract_count(list, "Missing") → 0 (default)
        """
        return next(
            (
                item.get("value", 0)
                for item in counts_list
                if item and item.get("name", "").lower() == name.lower()
            ),
            0,  
        )
