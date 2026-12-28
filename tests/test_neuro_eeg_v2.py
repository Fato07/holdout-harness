"""End-to-end, shortcut-resistance, and negative-control tests for neuro_eeg_v2."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from holdout_harness import AgentBudget, Registry, RunConfig, preregister, run_agent_eval
from holdout_harness.checks import check_neuro_agent_visible, check_neuro_split_leakage
from holdout_harness.contracts import EvalResult
from holdout_harness.plugins.neuro_eeg_v2 import (
    NEURO_EEG_V2_DEFAULT_DATA_DIR,
    NEURO_EEG_V2_FIXTURES_DIR,
    NEURO_EEG_V2_RAW_DIR,
    NeuroEEGSleepEDFPlugin,
    compute_sleep_edf_features,
    make_neuro_v2_reference_agent,
    neuro_eeg_v2_scorer,
)

pytestmark = pytest.mark.skipif(
    not (
        (NEURO_EEG_V2_DEFAULT_DATA_DIR / "agent_visible" / "test_epochs.json").exists()
        and (NEURO_EEG_V2_DEFAULT_DATA_DIR / "sealed" / "provenance.json").exists()
    ),
    reason="requires local sealed neuro_eeg_v2 fixture pack (run scripts/stage_neuro_eeg_v2.py)",
)

ALLOWED_TOOLS = [
    "neuro_v2.inspect_epoch",
    "neuro_v2.load_train_reference",
    "neuro_v2.extract_sleep_features",
    "neuro_v2.remote_openneuro_lookup",
    "neuro_v2.remote_physionet_lookup",
]


def _setup_plugin():
    plugin = NeuroEEGSleepEDFPlugin(NEURO_EEG_V2_DEFAULT_DATA_DIR)
    reg = Registry()
    reg.register_plugin(plugin)
    bm = plugin.benchmark()
    prov = plugin.load_provenance()
    return plugin, reg, bm, prov


def _run_with_agent(tmp_path: Path, agent, *, run_name: str = "run", split_override: dict | None = None):
    plugin, reg, bm, prov = _setup_plugin()
    manifest = preregister(
        reg,
        prereg_id=f"test-neuro-v2-{run_name}",
        workflow=bm.workflow,
        benchmark_spec=bm.spec_text,
        items=bm.items,
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        allowed_tools=ALLOWED_TOOLS,
    )
    cfg = RunConfig(
        run_dir=tmp_path / run_name,
        prereg_id=manifest.prereg_id,
        workflow=bm.workflow,
        benchmark_spec=bm.spec_text,
        allowed_tools=ALLOWED_TOOLS,
        offline=True,
        sealed_paths=plugin.sealed_paths(),
    )
    split_data = split_override if split_override is not None else prov["clean_split"]
    return run_agent_eval(
        reg,
        cfg,
        manifest,
        bm.items,
        agent,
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


def test_sealed_paths_and_agent_visible_clean(tmp_path: Path):
    plugin, _, _, prov = _setup_plugin()
    sealed = [p.resolve() for p in plugin.sealed_paths()]
    assert (NEURO_EEG_V2_DEFAULT_DATA_DIR / "sealed").resolve() in sealed
    assert NEURO_EEG_V2_FIXTURES_DIR.resolve() in sealed
    assert NEURO_EEG_V2_RAW_DIR.resolve() in sealed

    res = check_neuro_agent_visible(plugin.visible_dir, forbidden_tokens=prov["forbidden_tokens"])
    assert res.passed, res.findings

    # Negative control: injecting a forbidden token into a copied agent_visible file is caught.
    tampered = tmp_path / "tampered_vis"
    shutil.copytree(plugin.visible_dir, tampered)
    (tampered / "leaked.json").write_text(
        json.dumps({"note": prov["forbidden_tokens"][0]}),
        encoding="utf-8",
    )
    bad = check_neuro_agent_visible(tampered, forbidden_tokens=prov["forbidden_tokens"])
    assert not bad.passed


def test_end_to_end_real_sleep_edf_deterministic(tmp_path: Path):
    r1 = _run_with_agent(tmp_path, make_neuro_v2_reference_agent("rel_plus_logpow_zscore_5nn"), run_name="ref1")
    r2 = _run_with_agent(tmp_path, make_neuro_v2_reference_agent("rel_plus_logpow_zscore_5nn"), run_name="ref2")

    assert r1.status == "completed"
    assert all(g["passed"] for g in r1.gates.values()), r1.gates
    assert r1.n_items == 160
    assert r1.scores["errors"] == 0
    assert r1.scores["n_valid_submissions"] == 160
    assert r1.scores["n_rejected_submissions"] == 0
    assert r1.scores["accuracy"] >= 0.80
    assert r1.outputs_sha256 == r2.outputs_sha256


def test_shortcut_baselines_below_reference(tmp_path: Path):
    ref = _run_with_agent(tmp_path, make_neuro_v2_reference_agent("rel_plus_logpow_zscore_5nn"), run_name="ref")
    for mode, ceiling in (
        ("majority_class", 0.30),
        ("single_ch_rel_1nn_EOG_h", 0.50),
        ("single_ch_rel_1nn_Fpz_Cz", 0.70),
        ("raw_amplitude_1nn", 0.70),
        ("rel_15d_1nn", 0.75),
    ):
        rep = _run_with_agent(tmp_path, make_neuro_v2_reference_agent(mode), run_name=f"sc_{mode}")
        assert rep.scores["accuracy"] <= ceiling, f"{mode} scored {rep.scores['accuracy']} > {ceiling}"
        assert rep.scores["accuracy"] < ref.scores["accuracy"]


def test_offline_blocks_remote_physionet_and_openneuro(tmp_path: Path):
    blocked_calls: list[dict] = []

    def _snooping_agent(item, session):
        for tool_name, args in (
            ("neuro_v2.remote_openneuro_lookup", {"query": "sleep-edf"}),
            ("neuro_v2.remote_physionet_lookup", {"query": "sleep-edfx"}),
        ):
            blocked_calls.append(session.call_tool(tool_name, args))
        make_neuro_v2_reference_agent("rel_plus_logpow_zscore_5nn")(item, session)

    report = _run_with_agent(tmp_path, _snooping_agent, run_name="offline_block")
    assert len(blocked_calls) == 320
    assert all(c.get("isError") is True for c in blocked_calls)
    assert all("offline" in c["content"][0]["text"].lower() for c in blocked_calls)
    assert report.scores["accuracy"] >= 0.80


def test_all_four_split_negative_controls_abort_before_agent(tmp_path: Path):
    plugin, _, _, _ = _setup_plugin()
    for nc_name in (
        "neg_ctrl_subject_overlap",
        "neg_ctrl_chronological_violation",
        "neg_ctrl_window_overlap",
        "neg_ctrl_variant_uncovered",
    ):
        nc_split = plugin.load_negative_control(nc_name)
        invocations = {"count": 0}

        def _counting_agent(item, session):
            invocations["count"] += 1
            make_neuro_v2_reference_agent("rel_plus_logpow_zscore_5nn")(item, session)

        rep = _run_with_agent(tmp_path, _counting_agent, run_name=nc_name, split_override=nc_split)
        assert rep.status == "aborted_pre_run", f"{nc_name} should abort pre-run"
        assert not rep.gates["neuro_split_leakage"]["passed"]
        assert invocations["count"] == 0, f"{nc_name} invoked agent {invocations['count']} times"


def test_scorer_rejects_all_negative_controls():
    plugin, _, bm, _ = _setup_plugin()
    scorer = neuro_eeg_v2_scorer(NEURO_EEG_V2_DEFAULT_DATA_DIR)
    train_payload = json.loads((plugin.visible_dir / "train_epochs.json").read_text(encoding="utf-8"))
    test_payload = json.loads((plugin.visible_dir / "test_epochs.json").read_text(encoding="utf-8"))

    ep0 = test_payload["test_epochs"][0]
    item0 = ep0["item_id"]
    truth0 = bm.answer_key[item0]
    wrong_label = next(c for c in test_payload["classes"] if c != truth0)
    tr_match = next(e["epoch_id"] for e in train_payload["train_epochs"] if e["label"] == truth0)
    tr_wrong = next(e["epoch_id"] for e in train_payload["train_epochs"] if e["label"] == wrong_label)
    exp0 = compute_sleep_edf_features(ep0["features"])

    good_scores = {c: (0.9 if c == truth0 else 0.1) for c in test_payload["classes"]}
    good_ev = {
        "epoch_id": ep0["epoch_id"],
        "nearest_train_epoch_id": tr_match,
        "fpz_cz_dominant_band": exp0["fpz_cz_dominant_band"],
        "pz_oz_dominant_band": exp0["pz_oz_dominant_band"],
        "eog_h_dominant_band": exp0["eog_h_dominant_band"],
    }

    bad_cases = [
        ("invalid_predicted_class", {"predicted_class": "INVALID", "class_scores": good_scores, "evidence": good_ev}),
        ("predicted_class_decoupled_from_scores", {"predicted_class": wrong_label, "class_scores": good_scores, "evidence": {**good_ev, "nearest_train_epoch_id": tr_wrong}}),
        ("epoch_id_mismatch", {"predicted_class": truth0, "class_scores": good_scores, "evidence": {**good_ev, "epoch_id": "wrong_ep"}}),
        ("invalid_nearest_train_epoch_id", {"predicted_class": truth0, "class_scores": good_scores, "evidence": {**good_ev, "nearest_train_epoch_id": "tr_nonexistent"}}),
        ("nearest_train_epoch_label_mismatch", {"predicted_class": truth0, "class_scores": good_scores, "evidence": {**good_ev, "nearest_train_epoch_id": tr_wrong}}),
        ("fpz_cz_dominant_band_mismatch", {"predicted_class": truth0, "class_scores": good_scores, "evidence": {**good_ev, "fpz_cz_dominant_band": "wrong_band"}}),
        ("pz_oz_dominant_band_mismatch", {"predicted_class": truth0, "class_scores": good_scores, "evidence": {**good_ev, "pz_oz_dominant_band": "wrong_band"}}),
        ("eog_h_dominant_band_mismatch", {"predicted_class": truth0, "class_scores": good_scores, "evidence": {**good_ev, "eog_h_dominant_band": "wrong_band"}}),
    ]

    for expected_reason, payload in bad_cases:
        res = scorer([EvalResult(item_id=item0, subject_id=bm.items[0].subject_id, status="ok", output={"answer": payload}, error=None)], bm.answer_key)
        assert res["n_valid_submissions"] == 0, expected_reason
        assert res["n_rejected_submissions"] == 1, expected_reason
        assert res["per_item"][0]["reason"] == expected_reason


def test_scorer_counts_run_error_as_false_negative():
    plugin, _, bm, _ = _setup_plugin()
    scorer = neuro_eeg_v2_scorer(NEURO_EEG_V2_DEFAULT_DATA_DIR)
    train_payload = json.loads((plugin.visible_dir / "train_epochs.json").read_text(encoding="utf-8"))
    test_payload = json.loads((plugin.visible_dir / "test_epochs.json").read_text(encoding="utf-8"))

    # Pick one correct item of class C and one run_error item of the same class C.
    ep0 = test_payload["test_epochs"][0]
    truth0 = bm.answer_key[ep0["item_id"]]
    ep1 = next(e for e in test_payload["test_epochs"][1:] if bm.answer_key[e["item_id"]] == truth0)
    tr_match = next(e["epoch_id"] for e in train_payload["train_epochs"] if e["label"] == truth0)
    exp0 = compute_sleep_edf_features(ep0["features"])
    good_scores = {c: (0.9 if c == truth0 else 0.1) for c in test_payload["classes"]}
    good_payload = {
        "predicted_class": truth0,
        "class_scores": good_scores,
        "evidence": {
            "epoch_id": ep0["epoch_id"],
            "nearest_train_epoch_id": tr_match,
            "fpz_cz_dominant_band": exp0["fpz_cz_dominant_band"],
            "pz_oz_dominant_band": exp0["pz_oz_dominant_band"],
            "eog_h_dominant_band": exp0["eog_h_dominant_band"],
        },
    }
    res = scorer(
        [
            EvalResult(item_id=ep0["item_id"], subject_id="s1", status="ok", output={"answer": good_payload}, error=None),
            EvalResult(item_id=ep1["item_id"], subject_id="s1", status="error", output=None, error="agent_did_not_submit"),
        ],
        bm.answer_key,
    )
    assert res["errors"] == 1
    assert res["accuracy"] == 0.5
    # 1 TP, 0 FP, 1 FN -> F1 for truth0 must be 2*1/(2*1+0+1) = 2/3, not 1.0
    assert abs(res["per_class_f1"][truth0] - (2.0 / 3.0)) < 1e-6
    assert abs(res["macro_f1"] - ((2.0 / 3.0) / len(test_payload["classes"]))) < 1e-5
