"""Run the offline genomics_replay_v1 holdout evaluation end to end."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from holdout_harness import AgentBudget, Registry, RunConfig, preregister, run_agent_eval
from holdout_harness.checks import check_genomics_leakage, check_kb_leakage
from holdout_harness.plugins.genomics_replay import (
    DEFAULT_DATA_DIR,
    GenomicsReplayPlugin,
    apply_leaked_hpo_delta,
    build_leaked_kb_docs,
    genomics_replay_scorer,
    make_genomics_reference_agent,
)


def main() -> None:
    plugin = GenomicsReplayPlugin(DEFAULT_DATA_DIR)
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
        prereg_id="demo-genomics-replay-v1",
        workflow=bm.workflow,
        benchmark_spec=bm.spec_text,
        items=bm.items,
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        allowed_tools=allowed,
    )

    with tempfile.TemporaryDirectory(prefix="holdout_genomics_") as tmp:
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
            scorer=genomics_replay_scorer(DEFAULT_DATA_DIR),
            budget=AgentBudget(max_steps=8),
            extra_pre_gates=[
                lambda: (
                    "genomics_leakage",
                    check_genomics_leakage(
                        plugin.visible_dir,
                        forbidden_tokens=forbidden,
                        expected_hpo_snapshot_sha256=prov["hpo_snapshot_sha256"],
                    ).to_dict(),
                )
            ],
        )

        # Negative-control 1: own-paper KB injection caught by kb_leakage.
        leaked_kb = bm.kb_docs + build_leaked_kb_docs(DEFAULT_DATA_DIR)
        neg_kb = check_kb_leakage(
            leaked_kb,
            holdout_answers=list(bm.answer_key.values()),
            holdout_identifiers=forbidden,
        ).to_dict()

        # Negative-control 2: applying hpo_snapshot_leaked_delta.json caught by genomics_leakage.
        tampered_vis = tmp_path / "tampered_visible"
        shutil.copytree(plugin.visible_dir, tampered_vis)
        apply_leaked_hpo_delta(DEFAULT_DATA_DIR, tampered_vis / "hpo_snapshot_pre_cutoff.json")
        neg_snap = check_genomics_leakage(
            tampered_vis,
            forbidden_tokens=forbidden,
            expected_hpo_snapshot_sha256=prov["hpo_snapshot_sha256"],
        ).to_dict()

        out = {
            "clean_holdout_report": report.to_dict(),
            "negative_control_kb_leakage_arm": {
                "passed": neg_kb["passed"],
                "n_findings": len(neg_kb["findings"]),
                "expected_passed": False,
            },
            "negative_control_snapshot_delta_arm": {
                "passed": neg_snap["passed"],
                "n_findings": len(neg_snap["findings"]),
                "finding_kinds": sorted({f["kind"] for f in neg_snap["findings"]}),
                "expected_passed": False,
            },
        }
        print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
