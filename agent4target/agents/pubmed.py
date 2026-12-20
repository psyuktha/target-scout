from __future__ import annotations

import logging
import math
from typing import Any

from ..base_agent import BaseAgent
from ..schemas import LiteratureEvidence

logger = logging.getLogger(__name__)

PUBMED_BASE_URL  = "https://eutils.ncbi.nlm.nih.gov"
OPENALEX_BASE_URL = "https://api.openalex.org"
LOG_CEILING = math.log1p(100_000)

GENERIC_CONCEPTS = {
    "medicine", "biology", "internal medicine", "cancer",
    "chemistry", "biochemistry", "bioinformatics",
    "computational biology", "science", "physics", "mathematics",
    "research", "clinical trial", "disease", "pathology",
    "epidemiology", "public health", "health care",
}

CANCER_KEYWORDS = {
    "cancer", "carcinoma", "lymphoma", "leukemia",
    "sarcoma", "melanoma", "glioma", "myeloma", "blastoma",
    "adenocarcinoma", "mesothelioma", "neuroblastoma",
}


class PubMedAgent(BaseAgent[LiteratureEvidence]):
    """
    Fetches literature evidence from PubMed + OpenAlex.

    Answers: "How much does the scientific community know about this gene?"
    Secondary: "What cancer types and biological concepts appear in the literature?"

    Score meaning:
        0.0 = no papers found
        0.2 = ~10 papers (barely studied)
        0.4 = ~100 papers (moderately studied)
        0.6 = ~1,000 papers (well studied)
        0.8 = ~10,000 papers (extensively studied)
        1.0 = ~100,000 papers (BRCA1/TP53 level)
    """

    name = "pubmed"
    BASE_URL = PUBMED_BASE_URL

    def __init__(self, disease_term: str = "cancer", max_pmids: int = 10, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.disease_term = disease_term
        self.max_pmids    = max_pmids

    async def _search_pubmed(self, gene_symbol: str) -> tuple[int, list[str], str] | None:
        """
        Search PubMed for papers about this gene in cancer context.

        Returns:
            (n_papers, pmids, query_used)
            n_papers: total count (often millions reduced by filter)
            pmids:    list of top paper IDs (up to max_pmids)
            query:    exact query sent to PubMed (for reproducibility)

        Returns None when the search itself failed (network/HTTP error, or a response with no
        count). A genuine "0 papers" answer is NOT a failure and is returned as (0, [], query).
        """

        query = f"{gene_symbol}[Gene] AND {self.disease_term}"

        params = {
            "db":       "pubmed",
            "term":     query,
            "retmode":  "json",
            "retmax":   self.max_pmids,
            "sort":     "relevance",
            "usehistory": "n",
        }

        try:
            data = await self._get("/entrez/eutils/esearch.fcgi", params=params)
            result = data.get("esearchresult", {})

            if "count" not in result:
                logger.warning(f"[PubMed] Response for {gene_symbol} had no count: {data}")
                return None

            n_papers = int(result["count"])
            pmids    = result.get("idlist", [])

            logger.info(f"[PubMed] {gene_symbol}: {n_papers} papers found")
            return n_papers, pmids, query

        except Exception as e:
            logger.warning(f"[PubMed] Search failed for {gene_symbol}: {e}")
            return None

    async def _get_openalex_concepts(
        self,
        gene_symbol: str,
    ) -> tuple[list[str], list[str]]:
        """
        Fetch biological concept tags for this gene from OpenAlex.

        OpenAlex uses NLP to tag each paper with concepts automatically.
        We aggregate concept frequencies across the top 10 papers,
        filter out generic noise, and return:
            - top_concepts:           all specific concepts (sorted by frequency)
            - cancer_types_mentioned: subset that are specific cancer types

        Returns (top_concepts, cancer_types) as lists of strings.
        Returns ([], []) if OpenAlex call fails — not a blocker.
        """
        try:
            import httpx
            async with httpx.AsyncClient(timeout=15.0) as client:
                response = await client.get(
                    f"{OPENALEX_BASE_URL}/works",
                    params={
                        "search":   f"{gene_symbol} {self.disease_term}",
                        "per_page": 10,
                        "select":   "title,concepts,cited_by_count,publication_year",
                    }
                )
                response.raise_for_status()
                works = response.json().get("results", [])

        except Exception as e:
            logger.warning(f"[OpenAlex] Failed for {gene_symbol}: {e}")
            return [], []

        if not works:
            return [], []

        concept_counts: dict[str, int] = {}
        for work in works:
            for concept in work.get("concepts", []):
                name  = concept.get("display_name", "")
                score = concept.get("score", 0.0)
                if score > 0.3 and name.lower() not in GENERIC_CONCEPTS:
                    concept_counts[name] = concept_counts.get(name, 0) + 1

        sorted_concepts = sorted(
            concept_counts.items(),
            key=lambda x: x[1],
            reverse=True
        )[:8]

        top_concepts = [name for name, _ in sorted_concepts]

        cancer_types = []
        for name, _ in sorted_concepts:
            name_lower = name.lower()
            is_cancer_type = any(kw in name_lower for kw in CANCER_KEYWORDS)
            is_generic     = name_lower in {"cancer", "oncology"}
            if is_cancer_type and not is_generic:
                cancer_types.append(name)

        logger.info(
            f"[OpenAlex] {gene_symbol}: {len(top_concepts)} concepts, "
            f"{len(cancer_types)} cancer types"
        )
        return top_concepts, cancer_types


    def _normalize_count(self, n_papers: int) -> float:
        """
        Convert raw paper count to 0–1 score using log scale.

        Why log scale?
            Linear: BRCA1 (15k papers) would score 10x higher than a
                    gene with 1,500 papers. But both are "well studied."
            Log: The meaningful difference is between 1 paper and 10,
                 not between 15,000 and 15,010.

        Calibration:
            0 papers     → 0.000
            10 papers    → 0.207
            100 papers   → 0.414
            1,000 papers → 0.600
            10,000 papers → 0.800
            100,000 papers → 1.000
        """
        if n_papers <= 0:
            return 0.0
        return self.clamp(math.log1p(n_papers) / LOG_CEILING)

    async def collect(
        self,
        target_symbol: str,
        **kwargs: Any,
    ) -> LiteratureEvidence | None:
        """
        Fetch literature evidence for a gene.

        Args:
            target_symbol: Gene symbol, e.g. "BRCA1"

        Returns:
            LiteratureEvidence with:
              - score:                  0.0 – 1.0 (log-scaled paper count)
              - n_publications:         total papers found in PubMed
              - pmids:                  top paper IDs for citation
              - query_used:             exact PubMed query (reproducible)
              - top_concepts:           biological concepts from OpenAlex
              - cancer_types_mentioned: specific cancer types from literature
        """
        try:
            searched = await self._search_pubmed(target_symbol)
            if searched is None:
                # The search failed: report "no data", not "0 publications".
                return None
            n_papers, pmids, query = searched
            top_concepts, cancer_types = await self._get_openalex_concepts(target_symbol)
            score = self._normalize_count(n_papers)

            logger.info(
                f"[PubMed] {target_symbol}: score={score:.3f} "
                f"({n_papers} papers, {len(top_concepts)} concepts)"
            )

            return LiteratureEvidence(
                n_publications=n_papers,
                pmids=pmids[:self.max_pmids],
                query_used=query,
                top_concepts=top_concepts,
                cancer_types_mentioned=cancer_types,
                score=score,
                raw_value=float(n_papers),
                metadata={
                    "disease_term": self.disease_term,
                    "openalex_papers_analyzed": 10,
                    "log_ceiling": LOG_CEILING,
                },
            )

        except Exception as e:
            logger.error(f"[PubMed] Failed for {target_symbol}: {e}")
            return None
