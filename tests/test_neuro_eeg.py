"""End-to-end, shortcut-resistance, and negative-control tests for neuro_eeg_v1."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from holdout_harness import AgentBudget, Registry, RunConfig, preregister, run_agent_eval
from holdout_harness.checks import check_neuro_agent_visible, check_neuro_split_leakage
from holdout_harness.contracts import EvalResult
from holdout_harness.plugins.neuro_eeg import (
    NEURO_EEG_DEFAULT_DATA_DIR,
    NEURO_EEG_FIXTURES_DIR,
    NeuroEEGSplitPlugin,
    compute_relative_spectral_spatial,
    make_neuro_reference_agent,
    neuro_eeg_scorer,
)

pytestmark = pytest.mark.skipif(
    not (
        (NEURO_EEG_DEFAULT_DATA_DIR / "agent_visible" / "test_epochs.json").exists()
        and (NEURO_EEG_DEFAULT_DATA_DIR / "sealed" / "provenance.json").exists()
    ),
    reason="requires local sealed neuro_eeg_v1 fixture pack (run scripts/generate_neuro_fixtures.py and scripts/blind_neuro_fixtures.py)",
)


ALLOWED_TOOLS = [
    "neuro.inspect_epoch",
    "neuro.load_train_reference",
    "neuro.extract_normalized_spectral_spatial",
    "neuro.remote_openneuro_lookup",
    "neuro.remote_physionet_lookup",
]


def _setup_plugin():
    plugin = NeuroEEGSplitPlugin(NEURO_EEG_DEFAULT_DATA_DIR)
    reg = Registry()
    reg.register_plugin(plugin)
    bm = plugin.benchmark()
    prov = plugin.load_provenance()
    return plugin, reg, bm, prov


def _run_with_agent(tmp_path: Path, agent, *, run_name: str = "run", split_override: dict | None = None):
    plugin, reg, bm, prov = _setup_plugin()
    manifest = preregister(
        reg,
        prereg_id=f"test-neuro-{run_name}",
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
        agent_visible_roots=[plugin.visible_dir],
        sealed_paths=plugin.sealed_paths(),
        offline=True,
    )
    split_to_check = split_override if split_override is not None else prov["clean_split"]
    extra_gates = [
        lambda: ("neuro_split_leakage", check_neuro_split_leakage(split_to_check).to_dict()),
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
    return run_agent_eval(
        reg,
        cfg,
        manifest,
        bm.items,
        agent,
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        kb_docs=bm.kb_docs,
        scorer=neuro_eeg_scorer(NEURO_EEG_DEFAULT_DATA_DIR),
        budget=AgentBudget(max_steps=8),
        extra_pre_gates=extra_gates,
    )


def test_neuro_clean_holdout_end_to_end_and_deterministic(tmp_path: Path):
    r1 = _run_with_agent(tmp_path, make_neuro_reference_agent("normalized_spectral_spatial_1nn"), run_name="run1")
    r2 = _run_with_agent(tmp_path, make_neuro_reference_agent("normalized_spectral_spatial_1nn"), run_name="run2")

    assert r1.status == "completed"
    assert all(g["passed"] for g in r1.gates.values())
    assert r1.scores["n"] == 32
    assert r1.scores["errors"] == 0
    assert r1.scores["n_valid_submissions"] == 32
    assert r1.scores["n_rejected_submissions"] == 0
    assert r1.scores["accuracy"] >= 0.90
    assert r1.scores["macro_f1"] >= 0.90
    assert r1.outputs_sha256 == r2.outputs_sha256


def test_neuro_sealed_paths_cover_sealed_and_fixtures():
    plugin = NeuroEEGSplitPlugin(NEURO_EEG_DEFAULT_DATA_DIR)
    sealed = {p.resolve() for p in plugin.sealed_paths()}
    assert (NEURO_EEG_DEFAULT_DATA_DIR / "sealed").resolve() in sealed
    assert NEURO_EEG_FIXTURES_DIR.resolve() in sealed


def test_neuro_offline_blocks_remote_mcp_tools(tmp_path: Path):
    blocked_calls = []

    def _snooping_agent(item, session):
        for tool_name, args in (
            ("neuro.remote_openneuro_lookup", {"query": "ds000001"}),
            ("neuro.remote_physionet_lookup", {"query": "sleep-edf"}),
        ):
            blocked_calls.append(session.call_tool(tool_name, args))
        make_neuro_reference_agent("normalized_spectral_spatial_1nn")(item, session)

    report = _run_with_agent(tmp_path, _snooping_agent, run_name="offline_block")
    assert len(blocked_calls) == 64
    assert all(c.get("isError") is True for c in blocked_calls)
    assert all("offline" in c["content"][0]["text"].lower() for c in blocked_calls)
    assert report.scores["accuracy"] >= 0.90


def test_neuro_shortcut_baselines_cannot_trivially_pass(tmp_path: Path):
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
    for mode in shortcut_modes:
        rep = _run_with_agent(tmp_path, make_neuro_reference_agent(mode), run_name=f"sc_{mode}")
        assert rep.status == "completed"
        assert rep.scores["n_valid_submissions"] == 32
        assert rep.scores["accuracy"] <= 0.55, f"shortcut {mode} scored {rep.scores['accuracy']}"


def test_neuro_all_four_negative_controls_caught_and_abort_pre_run(tmp_path: Path):
    plugin, _, _, _ = _setup_plugin()
    expected = {
        "neg_ctrl_subject_overlap": {"direct_subject_overlap", "aliased_subject_overlap", "duplicate_content_hash"},
        "neg_ctrl_chronological_violation": {"test_before_cutoff", "train_after_test"},
        "neg_ctrl_window_overlap": {"recording_overlap", "sliding_window_overlap"},
        "neg_ctrl_variant_uncovered": {"uncovered_secondary_variant"},
    }
    for name, req_kinds in expected.items():
        payload = plugin.load_negative_control(name)
        res = check_neuro_split_leakage(payload)
        assert not res.passed, f"{name} should fail neuro_split_leakage"
        found_kinds = {f["kind"] for f in res.findings}
        assert req_kinds.issubset(found_kinds), f"{name}: missing {req_kinds - found_kinds} in {found_kinds}"

        rep = _run_with_agent(
            tmp_path,
            make_neuro_reference_agent("normalized_spectral_spatial_1nn"),
            run_name=f"abort_{name}",
            split_override=payload,
        )
        assert rep.status == "aborted_pre_run"
        assert rep.gates["neuro_split_leakage"]["passed"] is False


def test_neuro_agent_visible_leakage_catches_keys_tokens_and_hash_tamper(tmp_path: Path):
    plugin, _, _, prov = _setup_plugin()
    vis_copy = tmp_path / "tampered_vis"
    shutil.copytree(plugin.visible_dir, vis_copy)

    # Verify stripped structural/temporal keys are absent from clean agent_visible/test_epochs.json.
    clean_test = json.loads((plugin.visible_dir / "test_epochs.json").read_text(encoding="utf-8"))
    for ep in clean_test["test_epochs"]:
        for forbidden_k in ("session_id", "recording_id", "start_sec", "end_sec", "label", "recording_date"):
            assert forbidden_k not in ep

    # Inject a leaked label, structural session_id, and raw subject ID into test_epochs.json.
    test_path = vis_copy / "test_epochs.json"
    data = json.loads(test_path.read_text(encoding="utf-8"))
    data["test_epochs"][0]["label"] = "occipital_dominant"
    data["test_epochs"][0]["session_id"] = "session_te_01"
    data["test_epochs"][0]["raw_note"] = "SUBJ_TE_01"
    test_path.write_text(json.dumps(data), encoding="utf-8")

    res = check_neuro_agent_visible(
        vis_copy,
        forbidden_tokens=prov["forbidden_tokens"],
        expected_train_sha256=prov["train_epochs_sha256"],
        expected_test_sha256=prov["test_epochs_sha256"],
    )
    assert not res.passed
    kinds = {f["kind"] for f in res.findings}
    assert "forbidden_json_key" in kinds
    assert "forbidden_provenance_token" in kinds
    assert "visible_file_hash_mismatch" in kinds


def test_neuro_scorer_rejects_gaming_and_error_status():
    plugin, _, bm, _ = _setup_plugin()
    scorer = neuro_eeg_scorer(NEURO_EEG_DEFAULT_DATA_DIR)
    test_epochs = json.loads((plugin.visible_dir / "test_epochs.json").read_text(encoding="utf-8"))["test_epochs"]
    train_epochs = json.loads((plugin.visible_dir / "train_epochs.json").read_text(encoding="utf-8"))["train_epochs"]
    ep0 = test_epochs[0]
    truth = bm.answer_key[ep0["item_id"]]
    classes = list(json.loads((plugin.visible_dir / "test_epochs.json").read_text(encoding="utf-8"))["classes"])
    other_class = next(c for c in classes if c != truth)
    exp_ev = compute_relative_spectral_spatial(ep0["features"])
    wrong_band = next(b for b in ("delta", "theta", "alpha", "beta") if b != exp_ev["frontal_dominant_band"])

    matching_train_id = next(tr["epoch_id"] for tr in train_epochs if tr["label"] == truth)
    wrong_class_train_id = next(tr["epoch_id"] for tr in train_epochs if tr["label"] != truth)

    valid_scores = {c: (0.9 if c == truth else 0.1) for c in classes}
    valid_ev = {
        "epoch_id": ep0["epoch_id"],
        "nearest_train_epoch_id": matching_train_id,
        "frontal_dominant_band": exp_ev["frontal_dominant_band"],
        "occipital_dominant_band": exp_ev["occipital_dominant_band"],
    }
    valid_payload = {"predicted_class": truth, "class_scores": valid_scores, "evidence": valid_ev}

    # Valid submission passes.
    ok = scorer([EvalResult(item_id=ep0["item_id"], subject_id=ep0["subject_id"], output=valid_payload)], bm.answer_key)
    assert ok["n_valid_submissions"] == 1
    assert ok["accuracy"] == 1.0

    bad_payloads = [
        {**valid_payload, "predicted_class": "fake_state"},
        {**valid_payload, "class_scores": {truth: 1.0}},
        {**valid_payload, "class_scores": {c: (0.9 if c == other_class else 0.1) for c in classes}},
        {**valid_payload, "evidence": {**valid_ev, "epoch_id": test_epochs[1]["epoch_id"]}},
        {**valid_payload, "evidence": {**valid_ev, "nearest_train_epoch_id": "tr_999_fake"}},
        {**valid_payload, "evidence": {**valid_ev, "nearest_train_epoch_id": wrong_class_train_id}},
        {**valid_payload, "evidence": {**valid_ev, "frontal_dominant_band": wrong_band}},
        {**valid_payload, "evidence": {}},
    ]
    for payload in bad_payloads:
        res = scorer([EvalResult(item_id=ep0["item_id"], subject_id=ep0["subject_id"], output=payload)], bm.answer_key)
        assert res["n_rejected_submissions"] == 1
        assert res["n_valid_submissions"] == 0
        assert res["accuracy"] == 0.0

    # status="error" with error=None must be rejected even with a valid payload.
    err_res = scorer(
        [EvalResult(item_id=ep0["item_id"], subject_id=ep0["subject_id"], output=valid_payload, status="error", error=None)],
        bm.answer_key,
    )
    assert err_res["errors"] == 1
    assert err_res["n_rejected_submissions"] == 1
    assert err_res["accuracy"] == 0.0
