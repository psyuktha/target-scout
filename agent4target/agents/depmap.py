from __future__ import annotations

import io
import logging
import os
from typing import Any

import httpx
import pandas as pd

from ..base_agent import BaseAgent
from ..schemas import DependencyEvidence

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

DEPMAP_SUMMARY_URL = "https://depmap.org/portal/api/download/gene_dep_summary"

# Local cache path — set via env var or default to current directory
# The CSV is ~2MB so downloading once per session is fine
DEFAULT_CACHE_PATH = os.environ.get(
    "DEPMAP_CACHE_PATH",
    os.path.join(os.path.expanduser("~"), ".agent4target", "depmap_summary.csv")
)


class DepMapAgent(BaseAgent[DependencyEvidence]):
    """
    Fetches cancer dependency evidence from DepMap.

    Answers: "Do cancer cells depend on this gene to survive?"

    Key concepts:
        Dependent Cell Line   = gene effect score < -0.5 when knocked out
        Strongly Selective    = effect very strong AND cancer-type-specific
        Common Essential      = gene required by most cells including healthy ones
                                → WARNING: bad drug target (would be toxic everywhere)

    The CSV is downloaded once per session and cached locally.
    Subsequent calls read from the cache — no network needed.
    """

    name = "depmap"
    BASE_URL = DEPMAP_SUMMARY_URL
    def __init__(self, cache_path: str = DEFAULT_CACHE_PATH, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.cache_path = cache_path
        self._df: pd.DataFrame | None = None

    async def _load_dataframe(self) -> pd.DataFrame:
        """
        Load DepMap summary CSV.
        Downloads from DepMap portal if not cached locally.
        Returns a pandas DataFrame ready for gene lookup.
        """
        if self._df is not None:
            return self._df

        if os.path.exists(self.cache_path):
            logger.info(f"[DepMap] Loading from disk cache: {self.cache_path}")
            self._df = pd.read_csv(self.cache_path)
            return self._df

        logger.info("[DepMap] Downloading gene dependency summary from DepMap portal...")
        os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)

        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                response = await client.get(DEPMAP_SUMMARY_URL)
                response.raise_for_status()

            self._df = pd.read_csv(io.StringIO(response.text))
            self._df.to_csv(self.cache_path, index=False)
            logger.info(f"[DepMap] Downloaded and cached {len(self._df)} rows → {self.cache_path}")
            return self._df

        except Exception as e:
            logger.error(f"[DepMap] Failed to download CSV: {e}")
            raise

    def _find_gene_row(self, df: pd.DataFrame, gene_symbol: str) -> pd.Series | None:
        """
        Find the Chronos_Combined row for a gene symbol.

        The Gene column looks like: "BRCA1 (672)" — symbol followed by
        Entrez ID in parentheses. We match on the symbol prefix.

        Returns the first matching row, or None if not found.
        """

        chronos_mask = df["Dataset"] == "DependencyEnum.Chronos_Combined"
        gene_mask = (
            df["Gene"].str.startswith(gene_symbol + " ")
            | df["Gene"].str.startswith(gene_symbol + "(")
            | (df["Gene"] == gene_symbol)
        )

        matching = df[chronos_mask & gene_mask]

        if not matching.empty:
            return matching.iloc[0]

        fallback = df[gene_mask]
        if not fallback.empty:
            logger.warning(
                f"[DepMap] Gene {gene_symbol} found in {fallback.iloc[0]['Dataset']} "
                f"but not Chronos_Combined — using fallback"
            )
            return fallback.iloc[0]

        return None

    async def collect(
        self,
        target_symbol: str,
        **kwargs: Any,
    ) -> DependencyEvidence | None:
        """
        Fetch and score DepMap dependency evidence for a gene.

        Args:
            target_symbol: Gene symbol, e.g. "BRCA1"

        Returns:
            DependencyEvidence with:
              - score:                 0.0 – 1.0 (weighted formula, penalizes common essentials)
              - n_dependent_lines:     how many cancer cells die without this gene
              - n_total_lines:         total cancer cells tested
              - n_strongly_selective:  cancer-type-specific dependencies
              - is_common_essential:   True = healthy cells also need it (bad target)
              - dependency_fraction:   n_dependent / n_total
              - selectivity_fraction:  n_selective / n_total
        """
        try:
            df = await self._load_dataframe()
        except Exception as e:
            logger.error(f"[DepMap] Could not load dataframe: {e}")
            return None

        row = self._find_gene_row(df, target_symbol)

        if row is None:
            logger.info(f"[DepMap] Gene '{target_symbol}' not found in DepMap CSV")
            return None

        try:
            n_dependent = int(row["Dependent Cell Lines"])
            n_total     = int(row["Cell Lines with Data"])
            n_selective = int(row.get("Strongly Selective", 0))

            raw_ce = row.get("Common Essential", False)
            if isinstance(raw_ce, str):
                is_common_essential = raw_ce.strip().lower() == "true"
            else:
                is_common_essential = bool(raw_ce)

            dataset = str(row.get("Dataset", "Chronos_Combined"))

            dep_fraction = n_dependent / n_total if n_total > 0 else 0.0
            sel_fraction = n_selective / n_total if n_total > 0 else 0.0

            # ── Scoring formula ──────────────────────────────────────────────
            # Base: weighted combination of dependency + selectivity
            #   0.6 × dep_fraction = primary signal (how many cells die)
            #   0.4 × sel_fraction = quality signal (cancer-specific death)
            # Penalty: -0.25 if common essential (healthy cells also need it)
            # Rationale: a gene that's essential everywhere is dangerous to drug

            raw_score      = (0.6 * dep_fraction) + (0.4 * sel_fraction)
            penalty        = 0.25 if is_common_essential else 0.0
            final_score    = self.clamp(raw_score - penalty)

            logger.info(
                f"[DepMap] {target_symbol}: {n_dependent}/{n_total} dependent "
                f"({dep_fraction:.1%}), selective={sel_fraction:.1%}, "
                f"CE={is_common_essential} → score={final_score:.3f}"
            )

            return DependencyEvidence(
                dataset=dataset,
                n_dependent_lines=n_dependent,
                n_total_lines=n_total,
                n_strongly_selective=n_selective,
                is_common_essential=is_common_essential,
                dependency_fraction=round(dep_fraction, 4),
                selectivity_fraction=round(sel_fraction, 4),
                score=final_score,
                raw_value=round(raw_score, 4),  # before penalty
                metadata={
                    "penalty_applied": penalty,
                    "penalty_reason": "common_essential" if is_common_essential else None,
                    "dataset": dataset,
                    "gene_column_value": str(row["Gene"]),
                },
            )

        except Exception as e:
            logger.error(f"[DepMap] Error processing row for {target_symbol}: {e}")
            return None

    async def clear_cache(self) -> None:
        """
        Delete the local CSV cache.
        Call this to force re-download of the latest DepMap data.
        """
        self._df = None
        if os.path.exists(self.cache_path):
            os.remove(self.cache_path)
            logger.info(f"[DepMap] Cache cleared: {self.cache_path}")
