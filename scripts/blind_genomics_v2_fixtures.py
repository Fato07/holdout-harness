"""Blind 10 post-cutoff public rare-disease cases from fixtures/genomics_v2_candidates/ into data/genomics_v2/.

Consumes BioFM Scientist's staged genomics_v2_candidates pack (4 v1 cases + 6 new post-Dec-1-2026
Europe PMC open-access case reports), strips all provenance/HGVS/decoy flags from agent_visible/,
strips verified_absent_pmids and gene disease-name lists from the agent-visible HPO snapshot,
and writes provenance and the leaked-delta negative-control snapshot into sealed/.
Writes the blinded agent-visible HPO snapshot as hpo_snapshot_curation_lag.json (captured via the
JAX HPO API relying on curation lag, not a pre-2026-12-01 archive freeze).
Leaves data/genomics_v1/ and fixtures/genomics_candidates/ completely untouched.
"""

from __future__ import annotations

import hashlib
import json
import random
import shutil
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
CANDIDATES_DIR = _REPO_ROOT / "fixtures" / "genomics_v2_candidates"
MANIFEST_PATH = CANDIDATES_DIR / "candidates_manifest.json"
PRE_CUTOFF_SNAPSHOT_PATH = CANDIDATES_DIR / "hpo_snapshot_pre_cutoff.json"
LEAKED_DELTA_PATH = CANDIDATES_DIR / "hpo_snapshot_leaked_delta.json"
OUT_DIR = _REPO_ROOT / "data" / "genomics_v2"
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
    source_snap_sha = sha256_file(PRE_CUTOFF_SNAPSHOT_PATH)
    raw_snap = json.loads(PRE_CUTOFF_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    verified_absent_pmids = raw_snap.get("verified_absent_pmids", [])

    vis_dir = OUT_DIR / "agent_visible"
    sealed_dir = OUT_DIR / "sealed"
    vis_dir.mkdir(parents=True, exist_ok=True)
    sealed_dir.mkdir(parents=True, exist_ok=True)

    for d in (vis_dir, sealed_dir):
        for f in d.iterdir():
            if f.is_file():
                f.unlink()

    # Blind the agent-visible HPO snapshot: drop verified_absent_pmids (contains post-cutoff PMIDs)
    # and per-gene disease-label lists (unused by phenotype scoring, avoids disease-name leakage).
    blinded_genes = {
        gene: {
            "ncbi_gene_id": info.get("ncbi_gene_id"),
            "hpo_terms": [
                {"id": t["id"], "name": t.get("name", t.get("label", ""))}
                for t in info.get("hpo_terms", [])
            ],
        }
        for gene, info in raw_snap.get("genes", {}).items()
    }
    blinded_snap = {
        "snapshot_version": "genomics_v2_curation_lag",
        "snapshot_type": "curation_lag_api_capture_not_pre_cutoff_archive_freeze",
        "cutoff_date": raw_snap.get("cutoff_date", manifest.get("cutoff_date", "2026-12-01")),
        "frozen_utc": raw_snap.get("frozen_utc", ""),
        "source": raw_snap.get("source", ""),
        "provenance_note": raw_snap.get("provenance_note", ""),
        "gene_count": len(blinded_genes),
        "genes": blinded_genes,
    }
    snap_dst = vis_dir / "hpo_snapshot_curation_lag.json"
    snap_dst.write_text(json.dumps(blinded_snap, indent=2) + "\n", encoding="utf-8")
    snap_sha = sha256_file(snap_dst)

    if LEAKED_DELTA_PATH.exists():
        shutil.copy2(LEAKED_DELTA_PATH, sealed_dir / LEAKED_DELTA_PATH.name)

    visible_cases: list[dict] = []
    sealed_cases: list[dict] = []

    for idx, fx in enumerate(manifest["fixtures"], start=1):
        case_id = f"case_{idx:02d}"
        slot = fx.get("fixture_slot", fx.get("case_id", case_id))

        sealed_epmc_name = None
        actual_sha = None
        if fx.get("raw_epmc_path"):
            raw_epmc = Path(fx["raw_epmc_path"])
            actual_sha = sha256_file(raw_epmc)
            if fx.get("raw_epmc_sha256") and actual_sha != fx["raw_epmc_sha256"]:
                raise ValueError(
                    f"Raw Europe PMC SHA256 mismatch for {raw_epmc}: {actual_sha} != {fx['raw_epmc_sha256']}"
                )
            sealed_epmc_name = f"{case_id}_epmc.json"
            shutil.copy2(raw_epmc, sealed_dir / sealed_epmc_name)

        causal_gene = fx["causal_gene"]
        raw_variants = fx["candidate_variants"]
        assert len(raw_variants) == 10, f"Expected 10 candidate variants for {slot}, got {len(raw_variants)}"

        panel_rows: list[dict] = []
        variant_hgvs_tokens: list[str] = []
        for v in raw_variants:
            for k in ("hgvs", "hgvs_c", "hgvs_p"):
                if v.get(k):
                    variant_hgvs_tokens.append(str(v[k]))
            panel_rows.append({
                "gene": v["gene"],
                "consequence": v["consequence"],
                "zygosity": _normalize_zygosity(v["zygosity"]),
                "inheritance": v["inheritance"],
                "af": float(v["af"]),
            })

        rng = random.Random(f"holdout_genomics_v2:{SHUFFLE_SEED}:{case_id}")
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
            for t in fx.get("hpo_terms", fx.get("patient_hpo_terms", []))
        ]
        hpo_label_lowers = {t["label"].strip().lower() for t in hpo_terms if t.get("label")}

        visible_cases.append({
            "item_id": f"gen2_{case_id}",
            "subject_id": f"subj_gen2_{idx:02d}",
            "case_id": case_id,
            "patient_hpo_terms": hpo_terms,
            "candidate_variants": blinded_panel,
        })

        cv = fx.get("causal_variant", {})
        release_date = fx.get("release_date") or fx.get("pub_date", "")
        hgvs_str = fx.get("hgvs") or cv.get("hgvs_c") or (variant_hgvs_tokens[0] if variant_hgvs_tokens else "")
        disease_label = fx.get("disease_label", "")
        # Keep disease_label as a forbidden token unless it is literally identical to a patient HPO phenotype term label.
        disease_tok = disease_label if disease_label.strip().lower() not in hpo_label_lowers else ""
        forbidden = list(dict.fromkeys(
            str(tok) for tok in [
                *fx.get("forbidden_tokens", []),
                fx.get("pmid", ""),
                fx.get("pmcid", ""),
                fx.get("doi", ""),
                release_date,
                fx.get("pub_date", ""),
                disease_tok,
                hgvs_str,
                cv.get("hgvs_c", ""),
                cv.get("hgvs_p", ""),
                *variant_hgvs_tokens,
            ]
            if tok
        ))

        sealed_cases.append({
            "item_id": f"gen2_{case_id}",
            "subject_id": f"subj_gen2_{idx:02d}",
            "case_id": case_id,
            "fixture_slot": slot,
            "pmid": fx["pmid"],
            "pmcid": fx.get("pmcid", ""),
            "doi": fx.get("doi", ""),
            "release_date": release_date,
            "causal_gene": causal_gene,
            "causal_variant_id": causal_variant_id,
            "hgvs": hgvs_str,
            "disease_label": disease_label,
            "forbidden_tokens": forbidden,
            "raw_epmc_file": sealed_epmc_name,
            "raw_epmc_sha256": actual_sha,
        })
        print(f"Blinded {case_id} <- {slot} ({release_date}), 10 candidates, {len(hpo_terms)} HPO terms")

    cases_path = vis_dir / "cases.json"
    cases_path.write_text(
        json.dumps(
            {
                "schema": "holdout_genomics_cases_v2",
                "cutoff_date": manifest.get("cutoff_date", "2026-12-01"),
                "cutoff_filter": "PUB_DATE:[2026-12-01 TO 2026-12-31] open_access",
                "snapshot_provenance_note": manifest.get("snapshot_provenance_note", ""),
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
                "schema": "holdout_genomics_provenance_v2",
                "cutoff_date": manifest.get("cutoff_date", "2026-12-01"),
                "cutoff_filter": "PUB_DATE:[2026-12-01 TO 2026-12-31] open_access",
                "snapshot_provenance_note": manifest.get("snapshot_provenance_note", ""),
                "source_hpo_snapshot_sha256": source_snap_sha,
                "hpo_snapshot_sha256": snap_sha,
                "verified_absent_pmids": verified_absent_pmids,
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
    print("Wrote blinded genomics_v2 fixture pack to", OUT_DIR)
    print("cases.json sha256:", sha256_file(cases_path))
    print("agent_visible/hpo_snapshot_curation_lag.json sha256:", snap_sha)
    print("provenance.json sha256:", sha256_file(prov_path))


if __name__ == "__main__":
    main()
