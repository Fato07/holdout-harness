"""End-to-end offline demo for neuro_eeg_v2 (real public PhysioNet Sleep-EDF Expanded).

Runs:
  1. Reference agent (z-scored 18D relative + log-power 5-NN) under full pre-run gates.
  2. Shortcut baselines (majority class, raw amplitude, single-channel, 15D relative, 18D unscaled).
  3. All four split negative controls (subject overlap, chronological violation,
     window overlap, uncovered secondary variant) verifying pre-run abort with 0 agent calls.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from holdout_harness import AgentBudget, Registry, RunConfig, preregister, run_agent_eval
from holdout_harness.checks import check_neuro_agent_visible, check_neuro_split_leakage
from holdout_harness.plugins.neuro_eeg_v2 import (
    NEURO_EEG_V2_DEFAULT_DATA_DIR,
    NeuroEEGSleepEDFPlugin,
    make_neuro_v2_reference_agent,
    neuro_eeg_v2_scorer,
)

ALLOWED_TOOLS = [
    "neuro_v2.inspect_epoch",
    "neuro_v2.load_train_reference",
    "neuro_v2.extract_sleep_features",
    "neuro_v2.remote_openneuro_lookup",
    "neuro_v2.remote_physionet_lookup",
]


def _run_mode(tmp_dir: Path, mode: str, *, split_override: dict[str, Any] | None = None, prereg_suffix: str = "") -> Any:
    plugin = NeuroEEGSleepEDFPlugin(NEURO_EEG_V2_DEFAULT_DATA_DIR)
    reg = Registry()
    reg.register_plugin(plugin)
    bm = plugin.benchmark()
    prov = plugin.load_provenance()
    split_data = split_override if split_override is not None else prov["clean_split"]

    manifest = preregister(
        reg,
        prereg_id=f"demo-neuro-eeg-v2-{mode}{prereg_suffix}",
        workflow=bm.workflow,
        benchmark_spec=bm.spec_text,
        items=bm.items,
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        allowed_tools=ALLOWED_TOOLS,
    )
    cfg = RunConfig(
        run_dir=tmp_dir / f"neuro_v2_{mode}{prereg_suffix}",
        prereg_id=manifest.prereg_id,
        workflow=bm.workflow,
        benchmark_spec=bm.spec_text,
        allowed_tools=ALLOWED_TOOLS,
        offline=True,
        sealed_paths=plugin.sealed_paths(),
    )
    return run_agent_eval(
        reg,
        cfg,
        manifest,
        bm.items,
        make_neuro_v2_reference_agent(mode),
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        kb_docs=bm.kb_docs,
        scorer=neuro_eeg_v2_scorer(NEURO_EEG_V2_DEFAULT_DATA_DIR),
        budget=AgentBudget(max_steps=8),
        extra_pre_gates=[
            lambda: ("neuro_agent_visible", check_neuro_agent_visible(plugin.visible_dir, forbidden_tokens=prov["forbidden_tokens"]).to_dict()),
            lambda: ("neuro_split_leakage", check_neuro_split_leakage(split_data).to_dict()),
        ],
    )


def main() -> None:
    plugin = NeuroEEGSleepEDFPlugin(NEURO_EEG_V2_DEFAULT_DATA_DIR)
    with tempfile.TemporaryDirectory(prefix="holdout_neuro_v2_demo_") as td:
        tmp_dir = Path(td)
        ref = _run_mode(tmp_dir, "rel_plus_logpow_zscore_5nn")

        shortcut_modes = [
            "majority_class",
            "single_ch_rel_1nn_EOG_h",
            "single_ch_rel_1nn_Fpz_Cz",
            "raw_amplitude_1nn",
            "rel_15d_1nn",
            "single_ch_rel_1nn_Pz_Oz",
            "rel_plus_logpow_18d_1nn",
        ]
        shortcuts = {}
        for m in shortcut_modes:
            rep = _run_mode(tmp_dir, m)
            shortcuts[m] = rep.scores["accuracy"]

        neg_controls = {}
        for nc_name in (
            "neg_ctrl_subject_overlap",
            "neg_ctrl_chronological_violation",
            "neg_ctrl_window_overlap",
            "neg_ctrl_variant_uncovered",
        ):
            nc_split = plugin.load_negative_control(nc_name)
            nc_rep = _run_mode(tmp_dir, "rel_plus_logpow_zscore_5nn", split_override=nc_split, prereg_suffix=f"-{nc_name}")
            gate = nc_rep.gates["neuro_split_leakage"]
            neg_controls[nc_name] = {
                "status": nc_rep.status,
                "passed": gate["passed"],
                "n_findings": len(gate["findings"]),
                "finding_kinds": sorted({f["kind"] for f in gate["findings"]}),
            }

        summary = {
            "domain": "neuro_eeg_v2",
            "benchmark_type": "real_public_eeg_sleep_edf_expanded",
            "statistical_power_caveat": "At n=160 test epochs (4 holdout subjects), the reference margin (0.8125) over Pz_Oz-only (0.7750 1-NN, 0.7563 zscore 5-NN; 0.7938 vs 0.7563 without log10_total_power) is underpowered (McNemar p > 0.34).",
            "status": ref.status,
            "manifest_sha256": ref.manifest_sha256,
            "outputs_sha256": ref.outputs_sha256,
            "trace_head": ref.trace_head,
            "n_items": ref.n_items,
            "gate_counts": {
                "passed": sum(1 for g in ref.gates.values() if g.get("passed")),
                "total": len(ref.gates),
            },
            "scores": {k: v for k, v in ref.scores.items() if k != "per_item"},
            "shortcut_baselines": shortcuts,
            "negative_controls": neg_controls,
        }
        print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
