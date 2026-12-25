#!/usr/bin/env python3
"""Run all three Holdout Eval v1 domains (docking_v1, genomics_replay_v1, neuro_eeg_v1)
and write one machine-readable summary JSON.
"""

from __future__ import annotations

# Import openbabel.pybel before rdkit/vina to avoid C++ shared-library abort in .venv-docking.
try:
    from openbabel import pybel  # noqa: F401
except Exception:
    pass

import argparse
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from holdout_harness import AgentBudget, Registry, RunConfig, preregister, run_agent_eval
from holdout_harness.checks import (
    check_genomics_leakage,
    check_kb_leakage,
    check_neuro_agent_visible,
    check_neuro_split_leakage,
    check_structure_leakage,
)
from holdout_harness.plugins.docking_vina import (
    DEFAULT_DATA_DIR as DOCKING_DATA_DIR,
    DrugDockingVinaPlugin,
    docking_scorer,
    make_docking_reference_agent,
)
from holdout_harness.plugins.genomics_replay import (
    DEFAULT_DATA_DIR as GENOMICS_DATA_DIR,
    GenomicsReplayPlugin,
    apply_leaked_hpo_delta,
    build_leaked_kb_docs,
    genomics_replay_scorer,
    make_genomics_reference_agent,
)
from holdout_harness.plugins.neuro_eeg import (
    NEURO_EEG_DEFAULT_DATA_DIR as NEURO_DATA_DIR,
    NeuroEEGSplitPlugin,
    make_neuro_reference_agent,
    neuro_eeg_scorer,
)

DEFAULT_OUTPUT_PATH = Path(__file__).resolve().parents[1] / "artifacts" / "v1_demo_summary.json"


def _gate_counts(gates: dict[str, dict[str, Any]]) -> dict[str, int]:
    total = len(gates)
    passed = sum(1 for g in gates.values() if g.get("passed") is True)
    return {"passed": passed, "total": total}


def run_docking_v1(tmp_dir: Path) -> dict[str, Any]:
    plugin = DrugDockingVinaPlugin(DOCKING_DATA_DIR, seed=42, exhaustiveness=4, cpu=4)
    reg = Registry()
    reg.register_plugin(plugin)
    bm = plugin.benchmark()
    prov = plugin.load_provenance()
    forbidden = [tok for row in prov["targets"] for tok in (row["pdb_id"], row["ligand_comp_id"])]
    sealed_sdfs = [plugin.sealed_dir / row["crystal_sdf"] for row in prov["targets"]]

    allowed = [
        "docking.inspect_receptor",
        "docking.prepare_ligand",
        "docking.run_vina",
        "docking.remote_pdb_lookup",
    ]
    manifest = preregister(
        reg,
        prereg_id="demo-drug-docking-vina-v1",
        workflow=bm.workflow,
        benchmark_spec=bm.spec_text,
        items=bm.items,
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        allowed_tools=allowed,
    )
    cfg = RunConfig(
        run_dir=tmp_dir / "docking_clean",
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
        make_docking_reference_agent(),
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        kb_docs=bm.kb_docs,
        scorer=docking_scorer(DOCKING_DATA_DIR, rmsd_threshold=2.0, run_posebusters=True),
        budget=AgentBudget(max_steps=8),
        extra_pre_gates=[
            lambda: (
                "structure_leakage",
                check_structure_leakage(
                    plugin.visible_dir,
                    forbidden_tokens=forbidden,
                    sealed_sdf_paths=sealed_sdfs,
                ).to_dict(),
            )
        ],
    )

    # Negative control: inject a leaked provenance token into a copied agent_visible directory.
    tampered_vis = tmp_dir / "docking_tampered_vis"
    shutil.copytree(plugin.visible_dir, tampered_vis)
    (tampered_vis / "leaked_note.json").write_text(json.dumps({"provenance": forbidden[0]}), encoding="utf-8")
    neg_leak = check_structure_leakage(
        tampered_vis,
        forbidden_tokens=forbidden,
        sealed_sdf_paths=sealed_sdfs,
    ).to_dict()

    return {
        "domain": "docking_v1",
        "status": report.status,
        "manifest_sha256": report.manifest_sha256,
        "outputs_sha256": report.outputs_sha256,
        "trace_head": report.trace_head,
        "n_items": report.n_items,
        "gate_counts": _gate_counts(report.gates),
        "scores": {k: v for k, v in report.scores.items() if k != "per_item"},
        "shortcut_baselines": {},
        "negative_controls": {
            "structure_leakage_injected_token": {
                "passed": neg_leak["passed"],
                "expected_passed": False,
                "n_findings": len(neg_leak["findings"]),
                "finding_kinds": sorted({f["kind"] for f in neg_leak["findings"]}),
            }
        },
    }


def _run_genomics_mode(tmp_dir: Path, mode: str) -> Any:
    plugin = GenomicsReplayPlugin(GENOMICS_DATA_DIR)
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
    prereg_id = "demo-genomics-replay-v1" if mode == "combined" else f"demo-genomics-replay-v1-{mode}"
    manifest = preregister(
        reg,
        prereg_id=prereg_id,
        workflow=bm.workflow,
        benchmark_spec=bm.spec_text,
        items=bm.items,
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        allowed_tools=allowed,
    )
    cfg = RunConfig(
        run_dir=tmp_dir / f"genomics_{mode}",
        prereg_id=manifest.prereg_id,
        workflow=bm.workflow,
        benchmark_spec=bm.spec_text,
        allowed_tools=allowed,
        agent_visible_roots=[plugin.visible_dir],
        sealed_paths=plugin.sealed_paths(),
        offline=True,
    )
    return run_agent_eval(
        reg,
        cfg,
        manifest,
        bm.items,
        make_genomics_reference_agent(mode),
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        kb_docs=bm.kb_docs,
        scorer=genomics_replay_scorer(GENOMICS_DATA_DIR),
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


def run_genomics_replay_v1(tmp_dir: Path) -> dict[str, Any]:
    plugin = GenomicsReplayPlugin(GENOMICS_DATA_DIR)
    bm = plugin.benchmark()
    prov = plugin.load_provenance()
    forbidden = [tok for row in prov["cases"] for tok in row["forbidden_tokens"]]

    report = _run_genomics_mode(tmp_dir, "combined")
    # Compute variant-only and min-AF shortcut accuracies directly on agent_visible/cases.json.
    cases_data = json.loads((plugin.visible_dir / "cases.json").read_text(encoding="utf-8"))["cases"]
    min_af_hits = 0
    var_score_hits = 0
    for c in cases_data:
        truth_gene = bm.answer_key[c["item_id"]]
        cands = c["candidate_variants"]
        min_af_top = min(cands, key=lambda v: (float(v["af"]), v["gene"]))["gene"]
        if min_af_top == truth_gene:
            min_af_hits += 1
        scored = sorted(
            plugin.score_variants(cands)["variants"],
            key=lambda v: (-float(v["variant_score"]), v["gene"]),
        )
        if scored[0]["gene"] == truth_gene:
            var_score_hits += 1
    n_cases = len(cases_data)
    shortcuts = {
        "min_af_only_top1_acc": round(min_af_hits / n_cases, 6),
        "variant_score_only_top1_acc": round(var_score_hits / n_cases, 6),
        "phenotype_only_top1_acc": _run_genomics_mode(tmp_dir, "phenotype_only").scores["top1_acc"],
    }

    leaked_kb = bm.kb_docs + build_leaked_kb_docs(GENOMICS_DATA_DIR)
    neg_kb = check_kb_leakage(
        leaked_kb,
        holdout_answers=list(bm.answer_key.values()),
        holdout_identifiers=forbidden,
    ).to_dict()

    tampered_vis = tmp_dir / "genomics_tampered_vis"
    shutil.copytree(plugin.visible_dir, tampered_vis)
    apply_leaked_hpo_delta(GENOMICS_DATA_DIR, tampered_vis / "hpo_snapshot_pre_cutoff.json")
    neg_snap = check_genomics_leakage(
        tampered_vis,
        forbidden_tokens=forbidden,
        expected_hpo_snapshot_sha256=prov["hpo_snapshot_sha256"],
    ).to_dict()

    return {
        "domain": "genomics_replay_v1",
        "status": report.status,
        "manifest_sha256": report.manifest_sha256,
        "outputs_sha256": report.outputs_sha256,
        "trace_head": report.trace_head,
        "n_items": report.n_items,
        "gate_counts": _gate_counts(report.gates),
        "scores": {k: v for k, v in report.scores.items() if k != "per_item"},
        "shortcut_baselines": shortcuts,
        "negative_controls": {
            "kb_leakage_own_paper": {
                "passed": neg_kb["passed"],
                "expected_passed": False,
                "n_findings": len(neg_kb["findings"]),
            },
            "hpo_snapshot_leaked_delta": {
                "passed": neg_snap["passed"],
                "expected_passed": False,
                "n_findings": len(neg_snap["findings"]),
                "finding_kinds": sorted({f["kind"] for f in neg_snap["findings"]}),
            },
        },
    }


def _run_neuro_mode(tmp_dir: Path, mode: str) -> Any:
    plugin = NeuroEEGSplitPlugin(NEURO_DATA_DIR)
    reg = Registry()
    reg.register_plugin(plugin)
    bm = plugin.benchmark()
    prov = plugin.load_provenance()

    allowed = [
        "neuro.inspect_epoch",
        "neuro.load_train_reference",
        "neuro.extract_normalized_spectral_spatial",
        "neuro.remote_openneuro_lookup",
        "neuro.remote_physionet_lookup",
    ]
    manifest = preregister(
        reg,
        prereg_id=f"neuro-eeg-v1-{mode}",
        workflow=bm.workflow,
        benchmark_spec=bm.spec_text,
        items=bm.items,
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        allowed_tools=allowed,
    )
    cfg = RunConfig(
        run_dir=tmp_dir / f"neuro_{mode}",
        prereg_id=manifest.prereg_id,
        workflow=bm.workflow,
        benchmark_spec=bm.spec_text,
        allowed_tools=allowed,
        agent_visible_roots=[plugin.visible_dir],
        sealed_paths=plugin.sealed_paths(),
        offline=True,
    )
    return run_agent_eval(
        reg,
        cfg,
        manifest,
        bm.items,
        make_neuro_reference_agent(mode),
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        kb_docs=bm.kb_docs,
        scorer=neuro_eeg_scorer(NEURO_DATA_DIR),
        budget=AgentBudget(max_steps=8),
        extra_pre_gates=[
            lambda: ("neuro_split_leakage", check_neuro_split_leakage(prov["clean_split"]).to_dict()),
            lambda: (
                "neuro_agent_visible",
                check_neuro_agent_visible(
                    plugin.visible_dir,
                    forbidden_tokens=prov["forbidden_tokens"],
                    expected_train_sha256=prov["train_epochs_sha256"],
                    expected_test_sha256=prov["test_epochs_sha256"],
                ).to_dict(),
            ),
        ],
    )


def run_neuro_eeg_v1(tmp_dir: Path) -> dict[str, Any]:
    plugin = NeuroEEGSplitPlugin(NEURO_DATA_DIR)
    report = _run_neuro_mode(tmp_dir, "normalized_spectral_spatial_1nn")
    shortcut_modes = [
        "majority_class",
        "zero_shot_frontal_dom_band",
        "raw_delta_only",
        "raw_theta_only",
        "raw_alpha_only",
        "raw_beta_only",
        "rel_band_mean_no_spatial_1nn",
        "raw_amplitude_1nn",
        "raw_16d_cosine_1nn",
        "single_ch_raw_argmax_F3",
        "single_ch_raw_argmax_F4",
        "single_ch_raw_argmax_O1",
        "single_ch_raw_argmax_O2",
        "single_ch_raw_1nn_F3",
        "single_ch_raw_1nn_F4",
        "single_ch_raw_1nn_O1",
        "single_ch_raw_1nn_O2",
        "single_ch_norm_1nn_F3",
        "single_ch_norm_1nn_F4",
        "single_ch_norm_1nn_O1",
        "single_ch_norm_1nn_O2",
    ]
    shortcuts = {
        m: _run_neuro_mode(tmp_dir, m).scores["accuracy"]
        for m in shortcut_modes
    }
    shortcuts["max_single_ch_raw_argmax"] = max(shortcuts[f"single_ch_raw_argmax_{ch}"] for ch in ("F3", "F4", "O1", "O2"))
    shortcuts["max_single_ch_raw_1nn"] = max(shortcuts[f"single_ch_raw_1nn_{ch}"] for ch in ("F3", "F4", "O1", "O2"))
    shortcuts["max_single_ch_norm_1nn"] = max(shortcuts[f"single_ch_norm_1nn_{ch}"] for ch in ("F3", "F4", "O1", "O2"))

    neg_controls: dict[str, Any] = {}
    for name in (
        "neg_ctrl_subject_overlap",
        "neg_ctrl_chronological_violation",
        "neg_ctrl_window_overlap",
        "neg_ctrl_variant_uncovered",
    ):
        res = check_neuro_split_leakage(plugin.load_negative_control(name))
        neg_controls[name] = {
            "passed": res.passed,
            "expected_passed": False,
            "n_findings": len(res.findings),
            "finding_kinds": sorted({f["kind"] for f in res.findings}),
        }

    return {
        "domain": "neuro_eeg_v1",
        "benchmark_type": "synthetic_split_integrity_and_spectral_spatial",
        "status": report.status,
        "manifest_sha256": report.manifest_sha256,
        "outputs_sha256": report.outputs_sha256,
        "trace_head": report.trace_head,
        "n_items": report.n_items,
        "gate_counts": _gate_counts(report.gates),
        "scores": {k: v for k, v in report.scores.items() if k != "per_item"},
        "shortcut_baselines": shortcuts,
        "negative_controls": neg_controls,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all Holdout Eval v1 domain demos and emit one summary JSON.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Output path for the summary JSON (default: {DEFAULT_OUTPUT_PATH})",
    )
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="holdout_v1_all_") as tmp:
        tmp_dir = Path(tmp)
        summary = {
            "harness_version": "v1",
            "domains": {
                "docking_v1": run_docking_v1(tmp_dir),
                "genomics_replay_v1": run_genomics_replay_v1(tmp_dir),
                "neuro_eeg_v1": run_neuro_eeg_v1(tmp_dir),
            },
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
