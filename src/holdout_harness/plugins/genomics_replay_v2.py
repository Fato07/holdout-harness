"""Offline public rare-disease genomics replay plugin (genomics_replay_v2).

Uses 10 verified December 2026 open-access Europe PMC rare-disease case reports
(4 from v1 plus 6 new strictly post-2026-12-01 cases) and a SHA-256 pinned
offline JAX HPO gene-phenotype snapshot (91 unique genes, verified free of all
10 December 2026 PMIDs; relies on JAX HPO curation lag rather than a pre-Dec-1
archive freeze). Strictly separate from all frozen BioFM files and private keys.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from ..contracts import Benchmark, EvalItem
from .genomics_replay import (
    GenomicsReplayPlugin,
    build_leaked_kb_docs,
    genomics_replay_scorer,
    make_genomics_reference_agent,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_V2_DATA_DIR = _REPO_ROOT / "data" / "genomics_v2"
FIXTURES_V2_CANDIDATES_DIR = _REPO_ROOT / "fixtures" / "genomics_v2_candidates"
HPO_SNAPSHOT_V2_FILENAME = "hpo_snapshot_curation_lag.json"


class GenomicsReplayV2Plugin(GenomicsReplayPlugin):
    """Expanded 10-case offline rare-disease replay benchmark (genomics_replay_v2)."""

    name = "genomics_replay_v2"
    version = "0.2.0"
    domain = "genomics_replay"

    def __init__(
        self,
        data_dir: str | Path = DEFAULT_V2_DATA_DIR,
        *,
        hpo_snapshot_override: str | Path | None = None,
    ) -> None:
        super().__init__(data_dir=data_dir, hpo_snapshot_override=hpo_snapshot_override)

    def sealed_paths(self) -> list[Path]:
        """Seal both data/genomics_v2/sealed and fixtures/genomics_v2_candidates."""
        return [self.sealed_dir, FIXTURES_V2_CANDIDATES_DIR]

    def benchmark(self) -> Benchmark:
        prov = self.load_provenance()
        prov_by_item = {row["item_id"]: row for row in prov["cases"]}
        items: list[EvalItem] = []
        answer_key: dict[str, Any] = {}
        for c in self._cases_payload["cases"]:
            iid = c["item_id"]
            items.append(EvalItem(
                item_id=iid,
                subject_id=c["subject_id"],
                prompt=(
                    f"Prioritize the 10 candidate genes for blinded rare-disease case {c['case_id']} "
                    f"using only the offline HPO snapshot and variant panel, then submit top_gene, "
                    f"ranked_genes, and rationale_evidence."
                ),
                inputs={"case_id": c["case_id"]},
            ))
            answer_key[iid] = prov_by_item[iid]["causal_gene"]

        kb_docs = [
            "Rare-disease gene prioritization combines patient HPO phenotype matching with candidate variant consequence, population allele frequency, and inheritance-zygosity concordance.",
            "Offline holdout evaluation prohibits live literature or clinical database queries and requires complete permutations over the candidate panel.",
        ]
        spec_text = (
            f"genomics_replay_v2 offline rare-disease gene prioritization benchmark "
            f"(cutoff >= 2026-12-01, n={len(items)}, hpo_snapshot_type=curation_lag_not_pre_cutoff_freeze, "            f"hpo_snapshot_sha256={self._hpo_snapshot_sha256})."
        )
        return Benchmark(
            domain=self.domain,
            items=items,
            answer_key=answer_key,
            train_subjects=["subj_gen2_train_01", "subj_gen2_train_02"],
            kb_docs=kb_docs,
            workflow="genomics_replay.prioritize_case",
            spec_text=spec_text,
        )


def write_leaked_hpo_snapshot_v2(
    data_dir: str | Path = DEFAULT_V2_DATA_DIR,
    out_snapshot_path: str | Path | None = None,
) -> dict[str, Any]:
    """Negative-control helper: materialize sealed/hpo_snapshot_leaked_delta.json."""
    root = Path(data_dir)
    src = root / "sealed" / "hpo_snapshot_leaked_delta.json"
    if out_snapshot_path is not None:
        shutil.copy2(src, Path(out_snapshot_path))
    return json.loads(src.read_text(encoding="utf-8"))


__all__ = [
    "DEFAULT_V2_DATA_DIR",
    "FIXTURES_V2_CANDIDATES_DIR",
    "HPO_SNAPSHOT_V2_FILENAME",
    "GenomicsReplayV2Plugin",
    "build_leaked_kb_docs",
    "genomics_replay_scorer",
    "make_genomics_reference_agent",
    "write_leaked_hpo_snapshot_v2",
]
