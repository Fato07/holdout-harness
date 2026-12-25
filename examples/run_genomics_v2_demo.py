"""Run the offline genomics_replay_v2 (10-case) holdout evaluation end to end.

Note: the offline HPO snapshot (hpo_snapshot_curation_lag.json) was captured via the
public JAX HPO API relying on curation lag, not a pre-2026-12-01 archive freeze.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from holdout_harness import AgentBudget, Registry, RunConfig, preregister, run_agent_eval
from holdout_harness.checks import check_genomics_leakage, check_kb_leakage
from holdout_harness.plugins.genomics_replay_v2 import (
    DEFAULT_V2_DATA_DIR,
    HPO_SNAPSHOT_V2_FILENAME,
    GenomicsReplayV2Plugin,
    build_leaked_kb_docs,
    genomics_replay_scorer,
    make_genomics_reference_agent,
    write_leaked_hpo_snapshot_v2,
)


def main() -> None:
    plugin = GenomicsReplayV2Plugin(DEFAULT_V2_DATA_DIR)
    reg = Registry()
    reg.register_plugin(plugin)
    bm = plugin.benchmark()
    prov = plugin.load_provenance()
    forbidden = [tok for row in prov["cases"] for tok in row["forbidden_tokens"]]

    allowed = [
        "genomics_replay.inspect_case",
        "genomics_replay.lookup_hpo_genes",
        "genomics_replay.score_variants",
        "genomics_replay.remote_pubmed_lookup",
        "genomics_replay.remote_clinvar_lookup",
        "genomics_replay.remote_hpo_api_lookup",
    ]
    manifest = preregister(
        reg,
        prereg_id="demo-genomics-replay-v2",
        workflow=bm.workflow,
        benchmark_spec=bm.spec_text,
        items=bm.items,
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        allowed_tools=allowed,
    )

    with tempfile.TemporaryDirectory(prefix="holdout_genomics_v2_") as tmp:
        tmp_path = Path(tmp)
        cfg = RunConfig(
            run_dir=tmp_path / "run",
            prereg_id=manifest.prereg_id,
            workflow=bm.workflow,
            benchmark_spec=bm.spec_text,
            allowed_tools=allowed,
            agent_visible_roots=[plugin.visible_dir],
            sealed_paths=plugin.sealed_paths(),
            offline=True,
        )
        report = run_agent_eval(
            reg,
            cfg,
            manifest,
            bm.items,
            make_genomics_reference_agent("combined"),
            train_subjects=bm.train_subjects,
            answer_key=bm.answer_key,
            kb_docs=bm.kb_docs,
            scorer=genomics_replay_scorer(DEFAULT_V2_DATA_DIR),
            budget=AgentBudget(max_steps=8),
            extra_pre_gates=[
                lambda: (
                    "genomics_leakage",
                    check_genomics_leakage(
                        plugin.visible_dir,
                        forbidden_tokens=forbidden,
                        expected_hpo_snapshot_sha256=prov["hpo_snapshot_sha256"],
                        hpo_snapshot_filename=HPO_SNAPSHOT_V2_FILENAME,
                    ).to_dict(),
                )
            ],
        )

        # Shortcut baselines on clean snapshot: min_af, variant_score_only, phenotype_only.
        cases_payload = json.loads((plugin.visible_dir / "cases.json").read_text(encoding="utf-8"))
        min_af_hits = 0
        var_score_hits = 0
        for c in cases_payload["cases"]:
            truth = bm.answer_key[c["item_id"]]
            cands = c["candidate_variants"]
            top_af = min(cands, key=lambda v: (float(v["af"]), v["gene"]))["gene"]
            scored = plugin.score_variants(cands)["variants"]
            top_vs = min(scored, key=lambda v: (-float(v["variant_score"]), v["gene"]))["gene"]
            if top_af == truth:
                min_af_hits += 1
            if top_vs == truth:
                var_score_hits += 1

        pheno_manifest = preregister(
            reg,
            prereg_id="demo-genomics-replay-v2-pheno-clean",
            workflow=bm.workflow,
            benchmark_spec=bm.spec_text,
            items=bm.items,
            train_subjects=bm.train_subjects,
            answer_key=bm.answer_key,
            allowed_tools=allowed,
        )
        pheno_clean = run_agent_eval(
            reg,
            RunConfig(
                run_dir=tmp_path / "run_pheno_clean",
                prereg_id=pheno_manifest.prereg_id,
                workflow=bm.workflow,
                benchmark_spec=bm.spec_text,
                allowed_tools=allowed,
                agent_visible_roots=[plugin.visible_dir],
                sealed_paths=plugin.sealed_paths(),
                offline=True,
            ),
            pheno_manifest,
            bm.items,
            make_genomics_reference_agent("phenotype_only"),
            train_subjects=bm.train_subjects,
            answer_key=bm.answer_key,
            kb_docs=bm.kb_docs,
            scorer=genomics_replay_scorer(DEFAULT_V2_DATA_DIR),
            budget=AgentBudget(max_steps=8),
        )

        # Leaked-delta ablation: phenotype_only on leaked snapshot (quantifies inflation).
        leaked_snap_path = tmp_path / "leaked_hpo_snapshot.json"
        write_leaked_hpo_snapshot_v2(DEFAULT_V2_DATA_DIR, leaked_snap_path)
        leaked_plugin = GenomicsReplayV2Plugin(DEFAULT_V2_DATA_DIR, hpo_snapshot_override=leaked_snap_path)
        leaked_reg = Registry()
        leaked_reg.register_plugin(leaked_plugin)
        leaked_bm = leaked_plugin.benchmark()
        leaked_manifest = preregister(
            leaked_reg,
            prereg_id="demo-genomics-replay-v2-pheno-leaked",
            workflow=leaked_bm.workflow,
            benchmark_spec=leaked_bm.spec_text,
            items=leaked_bm.items,
            train_subjects=leaked_bm.train_subjects,
            answer_key=leaked_bm.answer_key,
            allowed_tools=allowed,
        )
        pheno_leaked = run_agent_eval(
            leaked_reg,
            RunConfig(
                run_dir=tmp_path / "run_pheno_leaked",
                prereg_id=leaked_manifest.prereg_id,
                workflow=leaked_bm.workflow,
                benchmark_spec=leaked_bm.spec_text,
                allowed_tools=allowed,
                agent_visible_roots=[leaked_plugin.visible_dir],
                sealed_paths=leaked_plugin.sealed_paths(),
                offline=True,
            ),
            leaked_manifest,
            leaked_bm.items,
            make_genomics_reference_agent("phenotype_only"),
            train_subjects=leaked_bm.train_subjects,
            answer_key=leaked_bm.answer_key,
            kb_docs=leaked_bm.kb_docs,
            scorer=genomics_replay_scorer(DEFAULT_V2_DATA_DIR, hpo_snapshot_override=leaked_snap_path),
            budget=AgentBudget(max_steps=8),
        )

        # Negative-control 1: own-paper KB injection caught by kb_leakage.
        leaked_kb = bm.kb_docs + build_leaked_kb_docs(DEFAULT_V2_DATA_DIR)
        neg_kb = check_kb_leakage(
            leaked_kb,
            holdout_answers=list(bm.answer_key.values()),
            holdout_identifiers=forbidden,
        ).to_dict()

        # Negative-control 2: swapping in hpo_snapshot_leaked_delta.json caught by genomics_leakage.
        tampered_vis = tmp_path / "tampered_visible"
        shutil.copytree(plugin.visible_dir, tampered_vis)
        write_leaked_hpo_snapshot_v2(DEFAULT_V2_DATA_DIR, tampered_vis / HPO_SNAPSHOT_V2_FILENAME)
        neg_snap = check_genomics_leakage(
            tampered_vis,
            forbidden_tokens=forbidden,
            expected_hpo_snapshot_sha256=prov["hpo_snapshot_sha256"],
            hpo_snapshot_filename=HPO_SNAPSHOT_V2_FILENAME,
        ).to_dict()

        n = len(bm.items)
        summary = {
            "domain": "genomics_replay_v2",
            "hpo_snapshot_provenance": "curation_lag_api_capture_not_pre_cutoff_archive_freeze",
            "status": report.status,
            "n_items": report.n_items,
            "manifest_sha256": report.manifest_sha256,
            "outputs_sha256": report.outputs_sha256,
            "trace_head": report.trace_head,
            "gate_counts": {
                "passed": sum(1 for g in report.gates.values() if g["passed"]),
                "total": len(report.gates),
            },
            "scores": {k: v for k, v in report.scores.items() if k != "per_item"},
            "shortcut_baselines": {
                "min_af_top1": round(min_af_hits / n, 6),
                "variant_score_only_top1": round(var_score_hits / n, 6),
                "phenotype_only_clean_top1": pheno_clean.scores["top1_acc"],
                "phenotype_only_leaked_top1": pheno_leaked.scores["top1_acc"],
                "leakage_inflation_delta": round(
                    pheno_leaked.scores["top1_acc"] - pheno_clean.scores["top1_acc"], 6
                ),
            },
            "negative_controls": {
                "own_paper_kb_leakage": {
                    "passed": neg_kb["passed"],
                    "n_findings": len(neg_kb["findings"]),
                },
                "hpo_leaked_delta_snapshot": {
                    "passed": neg_snap["passed"],
                    "n_findings": len(neg_snap["findings"]),
                },
            },
        }
        print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
