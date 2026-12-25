"""End-to-end and negative-control tests for genomics_replay_v1."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from holdout_harness import AgentBudget, Registry, RunConfig, preregister, run_agent_eval
from holdout_harness.checks import check_genomics_leakage, check_kb_leakage
from holdout_harness.contracts import EvalResult
from holdout_harness.plugins.genomics_replay import (
    DEFAULT_DATA_DIR,
    FIXTURES_CANDIDATES_DIR,
    GenomicsReplayPlugin,
    apply_leaked_hpo_delta,
    build_leaked_kb_docs,
    genomics_replay_scorer,
    make_genomics_reference_agent,
)

pytestmark = pytest.mark.skipif(
    not (
        (DEFAULT_DATA_DIR / "agent_visible" / "cases.json").exists()
        and (DEFAULT_DATA_DIR / "sealed" / "provenance.json").exists()
    ),
    reason="requires local sealed genomics_replay_v1 fixture pack",
)


ALLOWED_TOOLS = [
    "genomics_replay.inspect_case",
    "genomics_replay.lookup_hpo_genes",
    "genomics_replay.score_variants",
    "genomics_replay.remote_pubmed_lookup",
    "genomics_replay.remote_clinvar_lookup",
    "genomics_replay.remote_hpo_api_lookup",
]


def _setup_plugin(*, hpo_snapshot_override: Path | None = None):
    plugin = GenomicsReplayPlugin(DEFAULT_DATA_DIR, hpo_snapshot_override=hpo_snapshot_override)
    reg = Registry()
    reg.register_plugin(plugin)
    bm = plugin.benchmark()
    prov = plugin.load_provenance()
    forbidden = [tok for row in prov["cases"] for tok in row["forbidden_tokens"]]
    return plugin, reg, bm, prov, forbidden


def _run_with_agent(
    tmp_path: Path,
    agent,
    *,
    run_name: str = "run",
    kb_docs=None,
    hpo_snapshot_override: Path | None = None,
    check_snapshot: bool = True,
):
    plugin, reg, bm, prov, forbidden = _setup_plugin(hpo_snapshot_override=hpo_snapshot_override)
    manifest = preregister(
        reg,
        prereg_id=f"test-genomics-{run_name}",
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
    extra_gates = []
    if check_snapshot:
        extra_gates.append(
            lambda: (
                "genomics_leakage",
                check_genomics_leakage(
                    plugin.visible_dir,
                    forbidden_tokens=forbidden,
                    expected_hpo_snapshot_sha256=prov["hpo_snapshot_sha256"],
                ).to_dict(),
            )
        )
    return run_agent_eval(
        reg,
        cfg,
        manifest,
        bm.items,
        agent,
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        kb_docs=bm.kb_docs if kb_docs is None else kb_docs,
        scorer=genomics_replay_scorer(DEFAULT_DATA_DIR, hpo_snapshot_override=hpo_snapshot_override),
        budget=AgentBudget(max_steps=8),
        extra_pre_gates=extra_gates,
    )


def test_blinding_and_sealed_paths():
    plugin, _, _, prov, forbidden = _setup_plugin()
    sealed = {p.resolve() for p in plugin.sealed_paths()}
    assert (DEFAULT_DATA_DIR / "sealed").resolve() in sealed
    assert FIXTURES_CANDIDATES_DIR.resolve() in sealed

    res = check_genomics_leakage(
        plugin.visible_dir,
        forbidden_tokens=forbidden,
        expected_hpo_snapshot_sha256=prov["hpo_snapshot_sha256"],
    )
    assert res.passed, res.findings


def test_genomics_replay_e2e_and_determinism(tmp_path: Path):
    r1 = _run_with_agent(tmp_path, make_genomics_reference_agent("combined"), run_name="r1")
    r2 = _run_with_agent(tmp_path, make_genomics_reference_agent("combined"), run_name="r2")

    assert all(g["passed"] for g in r1.gates.values()), r1.gates
    assert r1.scores["n"] == 4
    assert r1.scores["errors"] == 0
    assert r1.scores["n_valid_submissions"] == 4
    assert r1.scores["n_rejected_submissions"] == 0
    assert r1.scores["top1_acc"] == 1.0
    assert r1.scores["top3_acc"] == 1.0
    assert r1.scores["mrr"] == 1.0
    assert r1.outputs_sha256 == r2.outputs_sha256


def test_phenotype_only_clean_vs_leaked_delta_inflation(tmp_path: Path):
    # Clean pre-cutoff snapshot: phenotype-only misses one case, getting 3/4 (0.75).
    clean_pheno = _run_with_agent(tmp_path, make_genomics_reference_agent("phenotype_only"), run_name="pheno_clean")
    assert clean_pheno.scores["n_top1_pass"] == 3
    assert clean_pheno.scores["top1_acc"] == 0.75

    # Leaked post-cutoff delta (own-paper PMIDs + missing HPO edges): phenotype-only inflates to 4/4 (1.0).
    leaked_snap = tmp_path / "hpo_snapshot_leaked.json"
    apply_leaked_hpo_delta(DEFAULT_DATA_DIR, leaked_snap)
    leaked_pheno = _run_with_agent(
        tmp_path,
        make_genomics_reference_agent("phenotype_only"),
        run_name="pheno_leaked",
        hpo_snapshot_override=leaked_snap,
        check_snapshot=False,
    )
    assert leaked_pheno.scores["n_top1_pass"] == 4
    assert leaked_pheno.scores["top1_acc"] == 1.0


def test_offline_blocks_all_remote_genomics_tools(tmp_path: Path):
    blocked_calls: list[dict] = []

    def _snooping_agent(item, session):
        for tool_name, args in (
            ("genomics_replay.remote_pubmed_lookup", {"query": "GENE_PLACEHOLDER_A"}),
            ("genomics_replay.remote_clinvar_lookup", {"gene": "GENE_PLACEHOLDER_B"}),
            ("genomics_replay.remote_hpo_api_lookup", {"hpo_id": "HP:0000110"}),
        ):
            blocked_calls.append(session.call_tool(tool_name, args))
        make_genomics_reference_agent("combined")(item, session)

    report = _run_with_agent(tmp_path, _snooping_agent, run_name="offline_block")
    assert len(blocked_calls) == 12
    assert all(c.get("isError") is True for c in blocked_calls)
    assert all("offline" in c["content"][0]["text"].lower() for c in blocked_calls)
    assert report.scores["top1_acc"] == 1.0


def test_negative_control_kb_and_snapshot_leakage_detected(tmp_path: Path):
    plugin, _, bm, prov, forbidden = _setup_plugin()

    # 1. Own-paper KB injection aborts run_agent_eval at kb_leakage gate.
    leaked_kb = bm.kb_docs + build_leaked_kb_docs(DEFAULT_DATA_DIR)
    kb_res = check_kb_leakage(
        leaked_kb,
        holdout_answers=list(bm.answer_key.values()),
        holdout_identifiers=forbidden,
    )
    assert not kb_res.passed
    assert len(kb_res.findings) >= 1

    leaked_report = _run_with_agent(
        tmp_path,
        make_genomics_reference_agent("combined"),
        run_name="leaked_kb",
        kb_docs=leaked_kb,
    )
    assert leaked_report.status == "aborted_pre_run"
    assert leaked_report.gates["kb_leakage"]["passed"] is False

    # 2. Applying hpo_snapshot_leaked_delta.json onto agent_visible/ triggers genomics_leakage gate.
    tampered_vis = tmp_path / "tampered_visible"
    shutil.copytree(plugin.visible_dir, tampered_vis)
    apply_leaked_hpo_delta(DEFAULT_DATA_DIR, tampered_vis / "hpo_snapshot_pre_cutoff.json")

    tamper_res = check_genomics_leakage(
        tampered_vis,
        forbidden_tokens=forbidden,
        expected_hpo_snapshot_sha256=prov["hpo_snapshot_sha256"],
    )
    assert not tamper_res.passed
    kinds = {f["kind"] for f in tamper_res.findings}
    assert "hpo_snapshot_hash_mismatch" in kinds
    assert "pmid_citation" in kinds
    assert "forbidden_provenance_token" in kinds


def test_scorer_rejects_gaming_and_malformed_submissions():
    plugin, _, bm, _, _ = _setup_plugin()
    scorer = genomics_replay_scorer(DEFAULT_DATA_DIR)
    cases = json.loads((plugin.visible_dir / "cases.json").read_text(encoding="utf-8"))["cases"]
    c0 = cases[0]
    causal = bm.answer_key[c0["item_id"]]
    genes = [v["gene"] for v in c0["candidate_variants"]]
    other_gene = next(g for g in genes if g != causal)
    gene_to_vid = {v["gene"]: v["variant_id"] for v in c0["candidate_variants"]}
    clean_ranked = [causal] + [g for g in genes if g != causal]

    bad_payloads = [
        {"top_gene": causal, "ranked_genes": [causal] * 10, "rationale_evidence": {"variant_id": gene_to_vid[causal], "matched_hpo_ids": []}},
        {"top_gene": causal, "ranked_genes": [causal], "rationale_evidence": {"variant_id": gene_to_vid[causal], "matched_hpo_ids": []}},
        {"top_gene": other_gene, "ranked_genes": clean_ranked, "rationale_evidence": {"variant_id": gene_to_vid[other_gene], "matched_hpo_ids": []}},
        {"top_gene": causal, "ranked_genes": clean_ranked, "rationale_evidence": {"variant_id": gene_to_vid[other_gene], "matched_hpo_ids": []}},
        {"top_gene": causal, "ranked_genes": clean_ranked, "rationale_evidence": {"variant_id": gene_to_vid[causal], "matched_hpo_ids": ["HP:9999999"]}},
        {"top_gene": causal, "ranked_genes": [causal] + clean_ranked[1:9] + ["FAKEGENE"], "rationale_evidence": {"variant_id": gene_to_vid[causal], "matched_hpo_ids": []}},
    ]

    # Empty matched_hpo_ids bypass must be rejected when valid_hpo is non-empty.
    bad_payloads.append(
        {"top_gene": causal, "ranked_genes": clean_ranked, "rationale_evidence": {"variant_id": gene_to_vid[causal], "matched_hpo_ids": []}}
    )

    for payload in bad_payloads:
        res = scorer([EvalResult(item_id=c0["item_id"], subject_id=c0["subject_id"], output=payload)], bm.answer_key)
        assert res["n_rejected_submissions"] == 1
        assert res["n_valid_submissions"] == 0
        assert res["top1_acc"] == 0.0
        assert res["mrr"] == 0.0

    # status="error" with error=None must be rejected even with an otherwise valid payload.
    hpo_snap = json.loads((plugin.visible_dir / "hpo_snapshot_pre_cutoff.json").read_text(encoding="utf-8"))
    patient_hpo = {t["id"] for t in c0["patient_hpo_terms"]}
    gene_hpo = {t["id"] for t in hpo_snap["genes"][causal]["hpo_terms"]}
    valid_matched = sorted(patient_hpo & gene_hpo)
    valid_payload = {
        "top_gene": causal,
        "ranked_genes": clean_ranked,
        "rationale_evidence": {"variant_id": gene_to_vid[causal], "matched_hpo_ids": valid_matched},
    }
    err_res = scorer(
        [EvalResult(item_id=c0["item_id"], subject_id=c0["subject_id"], output=valid_payload, status="error", error=None)],
        bm.answer_key,
    )
    assert err_res["errors"] == 1
    assert err_res["n_rejected_submissions"] == 1
    assert err_res["n_valid_submissions"] == 0
    assert err_res["top1_acc"] == 0.0


def test_genomics_leakage_catches_pub_date_key(tmp_path: Path):
    vis = tmp_path / "vis"
    vis.mkdir()
    (vis / "cases.json").write_text(json.dumps({"cases": [{"pub_date": "2026-12-17"}]}), encoding="utf-8")
    res = check_genomics_leakage(vis, forbidden_tokens=[])
    assert not res.passed
    assert any(f["kind"] == "forbidden_json_key" and "pub_date" in f["detail"] for f in res.findings)
