#!/usr/bin/env python3
"""Run offline neuro_eeg_v1 holdout demo, shortcut baselines, and all 4 leakage negative controls."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from holdout_harness import AgentBudget, Registry, RunConfig, preregister, run_agent_eval
from holdout_harness.checks import check_neuro_agent_visible, check_neuro_split_leakage
from holdout_harness.plugins.neuro_eeg import (
    NEURO_EEG_DEFAULT_DATA_DIR,
    NeuroEEGSplitPlugin,
    make_neuro_reference_agent,
    neuro_eeg_scorer,
)

ALLOWED_TOOLS = [
    "neuro.inspect_epoch",
    "neuro.load_train_reference",
    "neuro.extract_normalized_spectral_spatial",
    "neuro.remote_openneuro_lookup",
    "neuro.remote_physionet_lookup",
]


def _run_mode(tmp_dir: Path, mode: str) -> dict:
    plugin = NeuroEEGSplitPlugin(NEURO_EEG_DEFAULT_DATA_DIR)
    reg = Registry()
    reg.register_plugin(plugin)
    bm = plugin.benchmark()
    prov = plugin.load_provenance()

    manifest = preregister(
        reg,
        prereg_id=f"neuro-eeg-v1-{mode}",
        workflow=bm.workflow,
        benchmark_spec=bm.spec_text,
        items=bm.items,
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        allowed_tools=ALLOWED_TOOLS,
    )
    cfg = RunConfig(
        run_dir=tmp_dir / mode,
        prereg_id=manifest.prereg_id,
        workflow=bm.workflow,
        benchmark_spec=bm.spec_text,
        allowed_tools=ALLOWED_TOOLS,
        agent_visible_roots=[plugin.visible_dir],
        sealed_paths=plugin.sealed_paths(),
        offline=True,
    )
    extra_gates = [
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
    ]
    report = run_agent_eval(
        reg,
        cfg,
        manifest,
        bm.items,
        make_neuro_reference_agent(mode),
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        kb_docs=bm.kb_docs,
        scorer=neuro_eeg_scorer(NEURO_EEG_DEFAULT_DATA_DIR),
        budget=AgentBudget(max_steps=8),
        extra_pre_gates=extra_gates,
    )
    return {
        "status": report.status,
        "manifest_sha256": report.manifest_sha256,
        "outputs_sha256": report.outputs_sha256,
        "trace_head": report.trace_head,
        "n_items": report.n_items,
        "gates": report.gates,
        "scores": {k: v for k, v in report.scores.items() if k != "per_item"},
    }


def main() -> None:
    plugin = NeuroEEGSplitPlugin(NEURO_EEG_DEFAULT_DATA_DIR)
    with tempfile.TemporaryDirectory(prefix="neuro_eeg_demo_") as tmp:
        tmp_dir = Path(tmp)
        clean_report = _run_mode(tmp_dir, "normalized_spectral_spatial_1nn")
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
            m: _run_mode(tmp_dir, m)["scores"]["accuracy"]
            for m in shortcut_modes
        }
        shortcuts["max_single_ch_raw_argmax"] = max(shortcuts[f"single_ch_raw_argmax_{ch}"] for ch in ("F3", "F4", "O1", "O2"))
        shortcuts["max_single_ch_raw_1nn"] = max(shortcuts[f"single_ch_raw_1nn_{ch}"] for ch in ("F3", "F4", "O1", "O2"))
        shortcuts["max_single_ch_norm_1nn"] = max(shortcuts[f"single_ch_norm_1nn_{ch}"] for ch in ("F3", "F4", "O1", "O2"))

    neg_controls = {}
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

    print(json.dumps({
        "clean_holdout_report": clean_report,
        "shortcut_baselines_accuracy": shortcuts,
        "negative_control_arms": neg_controls,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
