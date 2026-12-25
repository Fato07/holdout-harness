"""Fresh-clone unit tests for neuro_eeg_v2 and genomics_replay_v2 plugins.

Uses synthetic temporary directories so a fresh public clone without gitignored
data/*/sealed/ or fixtures/ still exercises both v2 plugins, scorers, offline
blocking, and pre-run leakage gates.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from holdout_harness import AgentBudget, EvalResult, Registry, RunConfig, preregister, run_agent_eval
from holdout_harness.checks import (
    check_genomics_leakage,
    check_neuro_agent_visible,
    check_neuro_split_leakage,
)
from holdout_harness.plugins.genomics_replay_v2 import (
    HPO_SNAPSHOT_V2_FILENAME,
    GenomicsReplayV2Plugin,
    genomics_replay_scorer,
    make_genomics_reference_agent,
)
from holdout_harness.plugins.neuro_eeg_v2 import (
    NeuroEEGSleepEDFPlugin,
    compute_sleep_edf_features,
    make_neuro_v2_reference_agent,
    neuro_eeg_v2_scorer,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_synthetic_neuro_v2_dir(root: Path) -> Path:
    vis = root / "agent_visible"
    sealed = root / "sealed"
    vis.mkdir(parents=True)
    sealed.mkdir(parents=True)

    classes = ["W", "N2", "N3", "REM"]
    channels = ["Fpz_Cz", "Pz_Oz", "EOG_h"]
    bands = ["delta", "theta", "alpha", "sigma", "beta"]

    def _feat(cls_idx: int) -> dict:
        out = {}
        scale = 10.0 ** (cls_idx + 1)
        for ch_i, ch in enumerate(channels):
            vals = {b: 0.05 * scale for b in bands}
            vals[bands[(cls_idx + ch_i) % len(bands)]] = 0.80 * scale
            vals["rms"] = 10.0 + cls_idx
            out[ch] = vals
        return out

    train_epochs = []
    for i, cls in enumerate(classes):
        for rep in range(5):
            train_epochs.append({
                "epoch_id": f"tr_syn_{i}_{rep}",
                "subject_id": f"participant_tr_0{rep + 1}",
                "window_sec": 30.0,
                "stride_sec": 60.0,
                "sampling_rate_hz": 100.0,
                "features": _feat(i),
                "label": cls,
            })

    test_epochs = []
    by_item = {}
    by_epoch = {}
    test_id_map = []
    for i, cls in enumerate(classes):
        iid = f"neuro_v2_ep_{i + 1:03d}"
        eid = f"eval_v2_ep_{i + 1:03d}"
        # Intentionally NO subject_id in agent_visible/test_epochs.json
        test_epochs.append({
            "item_id": iid,
            "epoch_id": eid,
            "window_sec": 30.0,
            "stride_sec": 60.0,
            "sampling_rate_hz": 100.0,
            "features": _feat(i),
        })
        by_item[iid] = cls
        by_epoch[eid] = cls
        test_id_map.append({
            "item_id": iid,
            "eval_epoch_id": eid,
            "raw_epoch_id": f"raw_ep_{i}",
            "raw_subject_id": f"SC499{i}E0",
            "blind_subject_id": f"participant_te_0{(i % 2) + 1}",
            "recording_date": "1989-06-01",
            "content_sha256": f"hash_te_{i}",
        })

    split_spec = {"cutoff_date": "1989-05-20", "window_sec": 30.0, "stride_sec": 60.0, "min_guard_gap_sec": 30.0}
    (vis / "train_epochs.json").write_text(json.dumps({
        "domain": "neuro_eeg_v2",
        "benchmark_type": "synthetic_fresh_clone_unit_test",
        "classes": classes,
        "channels": channels,
        "bands": bands,
        "split_spec": split_spec,
        "train_epochs": train_epochs,
    }), encoding="utf-8")
    (vis / "test_epochs.json").write_text(json.dumps({
        "domain": "neuro_eeg_v2",
        "benchmark_type": "synthetic_fresh_clone_unit_test",
        "classes": classes,
        "channels": channels,
        "bands": bands,
        "split_spec": split_spec,
        "test_epochs": test_epochs,
    }), encoding="utf-8")
    (sealed / "test_labels.json").write_text(json.dumps({
        "domain": "neuro_eeg_v2",
        "by_item_id": by_item,
        "by_epoch_id": by_epoch,
    }), encoding="utf-8")

    clean_split = {
        "split_spec": split_spec,
        "train_epochs": [
            {
                "epoch_id": e["epoch_id"],
                "subject_id": f"SC400{idx}E0",
                "session_id": f"SES_TR_{idx}",
                "recording_id": f"REC_TR_{idx}",
                "start_sec": 0.0,
                "end_sec": 30.0,
                "recording_date": "1989-04-01",
                "content_sha256": f"hash_tr_{idx}",
            }
            for idx, e in enumerate(train_epochs)
        ],
        "test_epochs": [
            {
                "epoch_id": row["raw_epoch_id"],
                "subject_id": row["raw_subject_id"],
                "session_id": f"SES_TE_{idx}",
                "recording_id": f"REC_TE_{idx}",
                "start_sec": 0.0,
                "end_sec": 30.0,
                "recording_date": "1989-06-01",
                "content_sha256": row["content_sha256"],
            }
            for idx, row in enumerate(test_id_map)
        ],
        "eval_manifest": {
            "primary_subjects": sorted({row["raw_subject_id"] for row in test_id_map}),
            "secondary_variants": [],
        },
    }
    (sealed / "provenance.json").write_text(json.dumps({
        "domain": "neuro_eeg_v2",
        "test_id_map": test_id_map,
        "forbidden_tokens": ["SC4990E0", "participant_te_01", "participant_te_02"],
        "clean_split": clean_split,
    }), encoding="utf-8")
    return root


def _make_synthetic_genomics_v2_dir(root: Path) -> Path:
    vis = root / "agent_visible"
    sealed = root / "sealed"
    vis.mkdir(parents=True)
    sealed.mkdir(parents=True)

    genes = [f"SYNGENE{i:02d}" for i in range(1, 11)]
    snap = {
        "snapshot_version": "genomics_v2_curation_lag",
        "snapshot_type": "curation_lag_api_capture_not_pre_cutoff_archive_freeze",
        "cutoff_date": "2026-12-01",
        "gene_count": 10,
        "genes": {
            g: {
                "ncbi_gene_id": 1000 + idx,
                "hpo_terms": (
                    [{"id": "HP:0001250", "name": "Seizure"}, {"id": "HP:0001263", "name": "Global developmental delay"}]
                    if g == "SYNGENE01"
                    else [{"id": "HP:0000001", "name": "All"}]
                ),
            }
            for idx, g in enumerate(genes)
        },
    }
    snap_path = vis / HPO_SNAPSHOT_V2_FILENAME
    snap_path.write_text(json.dumps(snap, indent=2), encoding="utf-8")
    snap_sha = _sha256(snap_path)

    variants = []
    for idx, g in enumerate(genes, 1):
        variants.append({
            "variant_id": f"case_01_var_{idx:02d}",
            "gene": g,
            "consequence": "stop_gained" if g == "SYNGENE01" else "missense_variant",
            "zygosity": "heterozygous",
            "inheritance": "AD",
            "af": 0.0 if g == "SYNGENE01" else 0.005,
        })

    (vis / "cases.json").write_text(json.dumps({
        "schema": "holdout_genomics_cases_v2",
        "cutoff_date": "2026-12-01",
        "hpo_snapshot_file": HPO_SNAPSHOT_V2_FILENAME,
        "hpo_snapshot_sha256": snap_sha,
        "cases": [{
            "item_id": "gen2_case_01",
            "subject_id": "subj_gen2_01",
            "case_id": "case_01",
            "patient_hpo_terms": [
                {"id": "HP:0001250", "label": "Seizure"},
                {"id": "HP:0001263", "label": "Global developmental delay"},
            ],
            "candidate_variants": variants,
        }],
    }, indent=2), encoding="utf-8")

    (sealed / "provenance.json").write_text(json.dumps({
        "schema": "holdout_genomics_provenance_v2",
        "cutoff_date": "2026-12-01",
        "hpo_snapshot_sha256": snap_sha,
        "cases": [{
            "item_id": "gen2_case_01",
            "subject_id": "subj_gen2_01",
            "case_id": "case_01",
            "pmid": "99999999",
            "doi": "10.9999/synthetic.2026.12",
            "causal_gene": "SYNGENE01",
            "causal_variant_id": "case_01_var_01",
            "hgvs": "c.100C>T",
            "disease_label": "Synthetic rare disorder",
            "forbidden_tokens": ["99999999", "10.9999/synthetic.2026.12", "Synthetic rare disorder"],
        }],
    }, indent=2), encoding="utf-8")
    return root


def test_neuro_eeg_v2_fresh_clone_end_to_end_and_gates(tmp_path: Path):
    data_dir = _make_synthetic_neuro_v2_dir(tmp_path / "neuro_v2")
    plugin = NeuroEEGSleepEDFPlugin(data_dir)
    reg = Registry()
    reg.register_plugin(plugin)
    bm = plugin.benchmark()
    prov = plugin.load_provenance()

    # Verify subject_id is stripped from agent_visible/test_epochs.json and inspect_epoch
    te_payload = json.loads((plugin.visible_dir / "test_epochs.json").read_text(encoding="utf-8"))
    assert all("subject_id" not in ep for ep in te_payload["test_epochs"])
    assert "subject_id" not in reg.tools["neuro_v2.inspect_epoch"].fn(te_payload["test_epochs"][0]["epoch_id"])

    allowed = sorted(reg.tools.keys())
    manifest = preregister(
        reg,
        prereg_id="fresh-clone-neuro-v2",
        workflow=bm.workflow,
        benchmark_spec=bm.spec_text,
        items=bm.items,
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        allowed_tools=allowed,
    )
    report = run_agent_eval(
        reg,
        RunConfig(
            run_dir=tmp_path / "run_neuro",
            prereg_id=manifest.prereg_id,
            workflow=bm.workflow,
            benchmark_spec=bm.spec_text,
            allowed_tools=allowed,
            agent_visible_roots=[plugin.visible_dir],
            sealed_paths=plugin.sealed_paths(),
            offline=True,
        ),
        manifest,
        bm.items,
        make_neuro_v2_reference_agent("rel_plus_logpow_zscore_5nn"),
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        kb_docs=bm.kb_docs,
        scorer=neuro_eeg_v2_scorer(data_dir),
        budget=AgentBudget(max_steps=8),
        extra_pre_gates=[
            lambda: ("neuro_agent_visible", check_neuro_agent_visible(plugin.visible_dir, forbidden_tokens=prov["forbidden_tokens"]).to_dict()),
            lambda: ("neuro_split_leakage", check_neuro_split_leakage(prov["clean_split"]).to_dict()),
        ],
    )
    assert report.status == "completed"
    assert all(g["passed"] for g in report.gates.values()), report.gates
    assert report.scores["accuracy"] == 1.0
    assert report.scores["n_valid_submissions"] == 4

    # Scorer rejects fabricated dominant band evidence
    ep0 = te_payload["test_epochs"][0]
    exp0 = compute_sleep_edf_features(ep0["features"])
    bad = neuro_eeg_v2_scorer(data_dir)(
        [
            EvalResult(
                item_id=bm.items[0].item_id,
                subject_id=bm.items[0].subject_id,
                status="ok",
                output={
                    "answer": {
                        "predicted_class": "W",
                        "class_scores": {"W": 0.9, "N2": 0.1, "N3": 0.1, "REM": 0.1},
                        "evidence": {
                            "epoch_id": ep0["epoch_id"],
                            "nearest_train_epoch_id": "tr_syn_0_0",
                            "fpz_cz_dominant_band": "wrong_band",
                            "pz_oz_dominant_band": exp0["pz_oz_dominant_band"],
                            "eog_h_dominant_band": exp0["eog_h_dominant_band"],
                        },
                    }
                },
                error=None,
            )
        ],
        bm.answer_key,
    )
    assert bad["n_rejected_submissions"] == 1


def test_genomics_replay_v2_fresh_clone_end_to_end_and_gates(tmp_path: Path):
    data_dir = _make_synthetic_genomics_v2_dir(tmp_path / "genomics_v2")
    plugin = GenomicsReplayV2Plugin(data_dir)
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
        prereg_id="fresh-clone-genomics-v2",
        workflow=bm.workflow,
        benchmark_spec=bm.spec_text,
        items=bm.items,
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        allowed_tools=allowed,
    )
    report = run_agent_eval(
        reg,
        RunConfig(
            run_dir=tmp_path / "run_gen",
            prereg_id=manifest.prereg_id,
            workflow=bm.workflow,
            benchmark_spec=bm.spec_text,
            allowed_tools=allowed,
            agent_visible_roots=[plugin.visible_dir],
            sealed_paths=plugin.sealed_paths(),
            offline=True,
        ),
        manifest,
        bm.items,
        make_genomics_reference_agent("combined"),
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        kb_docs=bm.kb_docs,
        scorer=genomics_replay_scorer(data_dir),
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
    assert report.status == "completed"
    assert all(g["passed"] for g in report.gates.values()), report.gates
    assert report.scores["top1_acc"] == 1.0
    assert report.scores["n_valid_submissions"] == 1

    # Negative control: tampered curation-lag snapshot hash fails genomics_leakage
    (plugin.visible_dir / HPO_SNAPSHOT_V2_FILENAME).write_text('{"genes": {}, "leak": "99999999"}', encoding="utf-8")
    leak_res = check_genomics_leakage(
        plugin.visible_dir,
        forbidden_tokens=forbidden,
        expected_hpo_snapshot_sha256=prov["hpo_snapshot_sha256"],
        hpo_snapshot_filename=HPO_SNAPSHOT_V2_FILENAME,
    ).to_dict()
    assert leak_res["passed"] is False

    # Scorer rejects incomplete permutation
    bad = genomics_replay_scorer(data_dir)(
        [
            EvalResult(
                item_id="gen2_case_01",
                subject_id="subj_gen2_01",
                status="ok",
                output={"answer": {"top_gene": "SYNGENE01", "ranked_genes": ["SYNGENE01"], "rationale_evidence": {"variant_id": "case_01_var_01", "matched_hpo_ids": []}}},
                error=None,
            )
        ],
        bm.answer_key,
    )
    assert bad["n_rejected_submissions"] == 1
