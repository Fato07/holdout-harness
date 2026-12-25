"""Tests for the 10-case offline genomics_replay_v2 domain plugin (curation-lag HPO snapshot)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from holdout_harness import AgentBudget, EvalResult, Registry, RunConfig, preregister, run_agent_eval
from holdout_harness.checks import check_genomics_leakage
from holdout_harness.plugins.genomics_replay_v2 import (
    DEFAULT_V2_DATA_DIR,
    FIXTURES_V2_CANDIDATES_DIR,
    HPO_SNAPSHOT_V2_FILENAME,
    GenomicsReplayV2Plugin,
    build_leaked_kb_docs,
    genomics_replay_scorer,
    make_genomics_reference_agent,
    write_leaked_hpo_snapshot_v2,
)

pytestmark = pytest.mark.skipif(
    not (DEFAULT_V2_DATA_DIR / "sealed" / "provenance.json").exists(),
    reason="Sealed genomics_v2 fixtures not present (run scripts/blind_genomics_v2_fixtures.py locally)",
)

ALLOWED_TOOLS = [
    "genomics_replay.inspect_case",
    "genomics_replay.lookup_hpo_genes",
    "genomics_replay.score_variants",
    "genomics_replay.remote_pubmed_lookup",
    "genomics_replay.remote_clinvar_lookup",
    "genomics_replay.remote_hpo_api_lookup",
]


def _setup_plugin(hpo_snapshot_override: Path | None = None):
    plugin = GenomicsReplayV2Plugin(DEFAULT_V2_DATA_DIR, hpo_snapshot_override=hpo_snapshot_override)
    reg = Registry()
    reg.register_plugin(plugin)
    bm = plugin.benchmark()
    prov = plugin.load_provenance()
    forbidden = [tok for row in prov["cases"] for tok in row["forbidden_tokens"]]
    return plugin, reg, bm, prov, forbidden


def test_plugin_registration_and_sealing():
    plugin, reg, bm, _, _ = _setup_plugin()
    assert plugin.name == "genomics_replay_v2"
    assert len(bm.items) == 10
    assert "genomics_replay.prioritize_case" in reg.workflows
    sealed = plugin.sealed_paths()
    assert (DEFAULT_V2_DATA_DIR / "sealed") in sealed
    assert FIXTURES_V2_CANDIDATES_DIR in sealed


def test_end_to_end_deterministic_and_all_gates_pass(tmp_path: Path):
    plugin, reg, bm, prov, forbidden = _setup_plugin()
    reports = []
    for run_idx in (1, 2):
        manifest = preregister(
            reg,
            prereg_id=f"test-genomics-v2-ref-{run_idx}",
            workflow=bm.workflow,
            benchmark_spec=bm.spec_text,
            items=bm.items,
            train_subjects=bm.train_subjects,
            answer_key=bm.answer_key,
            allowed_tools=ALLOWED_TOOLS,
        )
        cfg = RunConfig(
            run_dir=tmp_path / f"run_{run_idx}",
            prereg_id=manifest.prereg_id,
            workflow=bm.workflow,
            benchmark_spec=bm.spec_text,
            allowed_tools=ALLOWED_TOOLS,
            agent_visible_roots=[plugin.visible_dir],
            sealed_paths=plugin.sealed_paths(),
            offline=True,
        )
        rep = run_agent_eval(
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
        reports.append(rep)

    r1, r2 = reports
    assert r1.status == "completed"
    assert all(g["passed"] for g in r1.gates.values()), r1.gates
    assert r1.n_items == 10
    assert r1.scores["errors"] == 0
    assert r1.scores["n_valid_submissions"] == 10
    assert r1.scores["n_rejected_submissions"] == 0
    assert r1.scores["top1_acc"] == 1.0
    assert r1.scores["mrr"] == 1.0
    assert r1.outputs_sha256 == r2.outputs_sha256


def test_shortcut_baselines_and_leaked_delta_inflation(tmp_path: Path):
    plugin, reg, bm, _, _ = _setup_plugin()
    cases_payload = json.loads((plugin.visible_dir / "cases.json").read_text(encoding="utf-8"))
    min_af_hits = 0
    var_score_hits = 0
    for c in cases_payload["cases"]:
        truth = bm.answer_key[c["item_id"]]
        cands = c["candidate_variants"]
        if min(cands, key=lambda v: (float(v["af"]), v["gene"]))["gene"] == truth:
            min_af_hits += 1
        scored = plugin.score_variants(cands)["variants"]
        if min(scored, key=lambda v: (-float(v["variant_score"]), v["gene"]))["gene"] == truth:
            var_score_hits += 1

    assert min_af_hits / 10 == pytest.approx(0.10)
    assert var_score_hits / 10 <= 0.20

    # Clean phenotype_only vs leaked-delta phenotype_only
    m_clean = preregister(
        reg,
        prereg_id="test-genomics-v2-pheno-clean",
        workflow=bm.workflow,
        benchmark_spec=bm.spec_text,
        items=bm.items,
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        allowed_tools=ALLOWED_TOOLS,
    )
    r_clean = run_agent_eval(
        reg,
        RunConfig(
            run_dir=tmp_path / "clean",
            prereg_id=m_clean.prereg_id,
            workflow=bm.workflow,
            benchmark_spec=bm.spec_text,
            allowed_tools=ALLOWED_TOOLS,
            agent_visible_roots=[plugin.visible_dir],
            sealed_paths=plugin.sealed_paths(),
            offline=True,
        ),
        m_clean,
        bm.items,
        make_genomics_reference_agent("phenotype_only"),
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        kb_docs=bm.kb_docs,
        scorer=genomics_replay_scorer(DEFAULT_V2_DATA_DIR),
        budget=AgentBudget(max_steps=8),
    )
    assert r_clean.scores["top1_acc"] == pytest.approx(0.40)

    leaked_snap = tmp_path / "leaked_hpo.json"
    write_leaked_hpo_snapshot_v2(DEFAULT_V2_DATA_DIR, leaked_snap)
    lp, lreg, lbm, _, _ = _setup_plugin(hpo_snapshot_override=leaked_snap)
    m_leaked = preregister(
        lreg,
        prereg_id="test-genomics-v2-pheno-leaked",
        workflow=lbm.workflow,
        benchmark_spec=lbm.spec_text,
        items=lbm.items,
        train_subjects=lbm.train_subjects,
        answer_key=lbm.answer_key,
        allowed_tools=ALLOWED_TOOLS,
    )
    r_leaked = run_agent_eval(
        lreg,
        RunConfig(
            run_dir=tmp_path / "leaked",
            prereg_id=m_leaked.prereg_id,
            workflow=lbm.workflow,
            benchmark_spec=lbm.spec_text,
            allowed_tools=ALLOWED_TOOLS,
            agent_visible_roots=[lp.visible_dir],
            sealed_paths=lp.sealed_paths(),
            offline=True,
        ),
        m_leaked,
        lbm.items,
        make_genomics_reference_agent("phenotype_only"),
        train_subjects=lbm.train_subjects,
        answer_key=lbm.answer_key,
        kb_docs=lbm.kb_docs,
        scorer=genomics_replay_scorer(DEFAULT_V2_DATA_DIR, hpo_snapshot_override=leaked_snap),
        budget=AgentBudget(max_steps=8),
    )
    assert r_leaked.scores["top1_acc"] == pytest.approx(0.90)
    assert r_leaked.scores["top1_acc"] - r_clean.scores["top1_acc"] == pytest.approx(0.50)


def test_offline_blocks_remote_tools(tmp_path: Path):
    plugin, reg, bm, _, _ = _setup_plugin()
    observed: list[dict] = []

    def _probing_agent(item, session):
        for tool_name, args in (
            ("genomics_replay.remote_pubmed_lookup", {"query": "rare disease case"}),
            ("genomics_replay.remote_clinvar_lookup", {"gene": "GENE1"}),
            ("genomics_replay.remote_hpo_api_lookup", {"hpo_id": "HP:0001250"}),
        ):
            observed.append(session.call_tool(tool_name, args))
        make_genomics_reference_agent("combined")(item, session)

    manifest = preregister(
        reg,
        prereg_id="test-genomics-v2-offline",
        workflow=bm.workflow,
        benchmark_spec=bm.spec_text,
        items=[bm.items[0]],
        train_subjects=bm.train_subjects,
        answer_key={bm.items[0].item_id: bm.answer_key[bm.items[0].item_id]},
        allowed_tools=ALLOWED_TOOLS,
    )
    rep = run_agent_eval(
        reg,
        RunConfig(
            run_dir=tmp_path / "offline",
            prereg_id=manifest.prereg_id,
            workflow=bm.workflow,
            benchmark_spec=bm.spec_text,
            allowed_tools=ALLOWED_TOOLS,
            agent_visible_roots=[plugin.visible_dir],
            sealed_paths=plugin.sealed_paths(),
            offline=True,
        ),
        manifest,
        [bm.items[0]],
        _probing_agent,
        train_subjects=bm.train_subjects,
        answer_key={bm.items[0].item_id: bm.answer_key[bm.items[0].item_id]},
        kb_docs=bm.kb_docs,
        scorer=genomics_replay_scorer(DEFAULT_V2_DATA_DIR),
        budget=AgentBudget(max_steps=10),
    )
    assert rep.status == "completed"
    assert len(observed) == 3
    assert all(r.get("isError") is True for r in observed)


def test_leakage_negative_controls_abort_pre_run(tmp_path: Path):
    plugin, reg, bm, prov, forbidden = _setup_plugin()
    invocations = 0

    def _counting_agent(item, session):
        nonlocal invocations
        invocations += 1
        make_genomics_reference_agent("combined")(item, session)

    # 1) Own-paper KB injection aborts pre-run via kb_leakage
    m1 = preregister(
        reg,
        prereg_id="test-genomics-v2-neg-kb",
        workflow=bm.workflow,
        benchmark_spec=bm.spec_text,
        items=bm.items,
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        allowed_tools=ALLOWED_TOOLS,
    )
    r1 = run_agent_eval(
        reg,
        RunConfig(
            run_dir=tmp_path / "neg_kb",
            prereg_id=m1.prereg_id,
            workflow=bm.workflow,
            benchmark_spec=bm.spec_text,
            allowed_tools=ALLOWED_TOOLS,
            agent_visible_roots=[plugin.visible_dir],
            sealed_paths=plugin.sealed_paths(),
            offline=True,
        ),
        m1,
        bm.items,
        _counting_agent,
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        kb_docs=bm.kb_docs + build_leaked_kb_docs(DEFAULT_V2_DATA_DIR),
        scorer=genomics_replay_scorer(DEFAULT_V2_DATA_DIR),
        budget=AgentBudget(max_steps=8),
    )
    assert r1.status == "aborted_pre_run"
    assert r1.gates["kb_leakage"]["passed"] is False
    assert invocations == 0

    # 2) Swapping leaked-delta HPO snapshot into visible dir aborts pre-run via genomics_leakage
    tampered = tmp_path / "tampered_vis"
    shutil.copytree(plugin.visible_dir, tampered)
    write_leaked_hpo_snapshot_v2(DEFAULT_V2_DATA_DIR, tampered / HPO_SNAPSHOT_V2_FILENAME)

    m2 = preregister(
        reg,
        prereg_id="test-genomics-v2-neg-snap",
        workflow=bm.workflow,
        benchmark_spec=bm.spec_text,
        items=bm.items,
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        allowed_tools=ALLOWED_TOOLS,
    )
    r2 = run_agent_eval(
        reg,
        RunConfig(
            run_dir=tmp_path / "neg_snap",
            prereg_id=m2.prereg_id,
            workflow=bm.workflow,
            benchmark_spec=bm.spec_text,
            allowed_tools=ALLOWED_TOOLS,
            agent_visible_roots=[tampered],
            sealed_paths=plugin.sealed_paths(),
            offline=True,
        ),
        m2,
        bm.items,
        _counting_agent,
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        kb_docs=bm.kb_docs,
        scorer=genomics_replay_scorer(DEFAULT_V2_DATA_DIR),
        budget=AgentBudget(max_steps=8),
        extra_pre_gates=[
            lambda: (
                "genomics_leakage",
                check_genomics_leakage(
                    tampered,
                    forbidden_tokens=forbidden,
                    expected_hpo_snapshot_sha256=prov["hpo_snapshot_sha256"],
                    hpo_snapshot_filename=HPO_SNAPSHOT_V2_FILENAME,
                ).to_dict(),
            )
        ],
    )
    assert r2.status == "aborted_pre_run"
    assert r2.gates["genomics_leakage"]["passed"] is False
    assert invocations == 0


def test_scorer_rejects_gaming_submissions():
    plugin, _, bm, _, _ = _setup_plugin()
    scorer = genomics_replay_scorer(DEFAULT_V2_DATA_DIR)
    cases_payload = json.loads((plugin.visible_dir / "cases.json").read_text(encoding="utf-8"))
    c0 = cases_payload["cases"][0]
    iid = c0["item_id"]
    sid = c0["subject_id"]
    genes = [v["gene"] for v in c0["candidate_variants"]]
    top_g = genes[0]
    top_vid = c0["candidate_variants"][0]["variant_id"]
    other_vid = c0["candidate_variants"][1]["variant_id"]

    bad_payloads = [
        {"top_gene": genes[1], "ranked_genes": genes, "rationale_evidence": {"variant_id": top_vid, "matched_hpo_ids": []}},
        {"top_gene": top_g, "ranked_genes": genes[:-1], "rationale_evidence": {"variant_id": top_vid, "matched_hpo_ids": []}},
        {"top_gene": top_g, "ranked_genes": genes, "rationale_evidence": {"variant_id": other_vid, "matched_hpo_ids": []}},
        {"top_gene": top_g, "ranked_genes": genes, "rationale_evidence": {"variant_id": top_vid, "matched_hpo_ids": ["HP:9999999"]}},
    ]
    for payload in bad_payloads:
        res = scorer([EvalResult(item_id=iid, subject_id=sid, status="ok", output={"answer": payload}, error=None)], bm.answer_key)
        assert res["n_valid_submissions"] == 0
        assert res["n_rejected_submissions"] == 1
