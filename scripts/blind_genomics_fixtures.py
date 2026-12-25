"""Blind post-cutoff public rare-disease cases from candidates_manifest.json into data/genomics_v1/.

Consumes BioFM Scientist's curated candidate_variants and hpo_snapshot_pre_cutoff.json,
strips all provenance/HGVS/decoy flags from agent_visible/, and moves raw Europe PMC
JSONs, provenance, and the leaked-delta negative-control fixture into sealed/.
"""

from __future__ import annotations

import hashlib
import json
import random
import shutil
from pathlib import Path

MANIFEST_PATH = Path("/workspace/holdout_harness/fixtures/genomics_candidates/candidates_manifest.json")
LEAKED_DELTA_PATH = Path("/workspace/holdout_harness/fixtures/genomics_candidates/hpo_snapshot_leaked_delta.json")
OUT_DIR = Path("/workspace/holdout_harness/data/genomics_v1")
SHUFFLE_SEED = 42


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _normalize_zygosity(raw: str) -> str:
    low = raw.strip().lower()
    if low.startswith("mosaic"):
        return "mosaic"
    return low


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    snap_src = Path(manifest["hpo_snapshot_path"])
    snap_sha = sha256_file(snap_src)
    if snap_sha != manifest["hpo_snapshot_sha256"]:
        raise ValueError(f"HPO snapshot SHA256 mismatch: {snap_sha} != {manifest['hpo_snapshot_sha256']}")

    vis_dir = OUT_DIR / "agent_visible"
    sealed_dir = OUT_DIR / "sealed"
    vis_dir.mkdir(parents=True, exist_ok=True)
    sealed_dir.mkdir(parents=True, exist_ok=True)

    for d in (vis_dir, sealed_dir):
        for f in d.iterdir():
            if f.is_file():
                f.unlink()

    snap_dst = vis_dir / "hpo_snapshot_pre_cutoff.json"
    shutil.copy2(snap_src, snap_dst)
    assert sha256_file(snap_dst) == snap_sha

    if LEAKED_DELTA_PATH.exists():
        shutil.copy2(LEAKED_DELTA_PATH, sealed_dir / LEAKED_DELTA_PATH.name)

    visible_cases: list[dict] = []
    sealed_cases: list[dict] = []

    for idx, fx in enumerate(manifest["fixtures"], start=1):
        case_id = f"case_{idx:02d}"
        slot = fx["fixture_slot"]
        raw_epmc = Path(fx["raw_epmc_path"])
        actual_sha = sha256_file(raw_epmc)
        if actual_sha != fx["raw_epmc_sha256"]:
            raise ValueError(f"Raw Europe PMC SHA256 mismatch for {raw_epmc}: {actual_sha} != {fx['raw_epmc_sha256']}")

        sealed_epmc_name = f"{case_id}_epmc.json"
        shutil.copy2(raw_epmc, sealed_dir / sealed_epmc_name)

        causal_gene = fx["causal_gene"]
        raw_variants = fx["candidate_variants"]
        assert len(raw_variants) == 10, f"Expected 10 candidate variants for {slot}, got {len(raw_variants)}"

        panel_rows: list[dict] = []
        for v in raw_variants:
            # Strip is_synthetic_decoy, hgvs_c, hgvs_p from agent-visible rows.
            panel_rows.append({
                "gene": v["gene"],
                "consequence": v["consequence"],
                "zygosity": _normalize_zygosity(v["zygosity"]),
                "inheritance": v["inheritance"],
                "af": float(v["af"]),
            })

        rng = random.Random(f"holdout_genomics_v1:{SHUFFLE_SEED}:{case_id}")
        rng.shuffle(panel_rows)

        causal_variant_id = None
        blinded_panel: list[dict] = []
        for v_idx, row in enumerate(panel_rows, start=1):
            vid = f"{case_id}_var_{v_idx:02d}"
            if row["gene"] == causal_gene:
                causal_variant_id = vid
            blinded_panel.append({"variant_id": vid, **row})

        assert causal_variant_id is not None

        hpo_terms = [
            {"id": t["id"], "label": t.get("label", t.get("name", ""))}
            for t in fx.get("hpo_terms", fx["patient_hpo_terms"])
        ]

        visible_cases.append({
            "item_id": f"gen_{case_id}",
            "subject_id": f"subj_gen_{idx:02d}",
            "case_id": case_id,
            "patient_hpo_terms": hpo_terms,
            "candidate_variants": blinded_panel,
        })

        # Comprehensive forbidden tokens list (PMID, PMCID, DOI, dates, disease label, HGVS).
        cv = fx.get("causal_variant", {})
        forbidden = list(dict.fromkeys(
            tok for tok in [
                *fx.get("forbidden_tokens", []),
                fx["pmid"],
                fx["pmcid"],
                fx["doi"],
                fx["release_date"],
                fx.get("pub_date", ""),
                fx["disease_label"],
                fx["hgvs"],
                cv.get("hgvs_c", ""),
                cv.get("hgvs_p", ""),
            ]
            if tok
        ))

        sealed_cases.append({
            "item_id": f"gen_{case_id}",
            "subject_id": f"subj_gen_{idx:02d}",
            "case_id": case_id,
            "fixture_slot": slot,
            "pmid": fx["pmid"],
            "pmcid": fx["pmcid"],
            "doi": fx["doi"],
            "release_date": fx["release_date"],
            "causal_gene": causal_gene,
            "causal_variant_id": causal_variant_id,
            "hgvs": fx["hgvs"],
            "disease_label": fx["disease_label"],
            "forbidden_tokens": forbidden,
            "raw_epmc_file": sealed_epmc_name,
            "raw_epmc_sha256": actual_sha,
        })
        print(f"Blinded {case_id} <- {slot} ({fx['release_date']}), 10 candidates, {len(hpo_terms)} HPO terms")

    cases_path = vis_dir / "cases.json"
    cases_path.write_text(
        json.dumps(
            {
                "schema": "holdout_genomics_cases_v1",
                "cutoff_date": manifest.get("cutoff_date", "2026-12-01"),
                "cutoff_filter": manifest["cutoff_filter"],
                "shuffle_seed": SHUFFLE_SEED,
                "hpo_snapshot_file": snap_dst.name,
                "hpo_snapshot_sha256": snap_sha,
                "cases": visible_cases,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    prov_path = sealed_dir / "provenance.json"
    prov_path.write_text(
        json.dumps(
            {
                "schema": "holdout_genomics_provenance_v1",
                "cutoff_date": manifest.get("cutoff_date", "2026-12-01"),
                "cutoff_filter": manifest["cutoff_filter"],
                "hpo_snapshot_sha256": snap_sha,
                "leaked_delta_file": LEAKED_DELTA_PATH.name if LEAKED_DELTA_PATH.exists() else None,
                "leaked_delta_sha256": sha256_file(LEAKED_DELTA_PATH) if LEAKED_DELTA_PATH.exists() else None,
                "cases_json_sha256": sha256_file(cases_path),
                "cases": sealed_cases,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print("Wrote blinded genomics fixture pack to", OUT_DIR)


if __name__ == "__main__":
    main()
