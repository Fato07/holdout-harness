"""Unit, negative-control, anti-gaming, and real-fixture tests for mlip_relax_v1.

Fresh-clone CI tests use HarmonicMockBackend on synthetic temporary fixtures
(< 1 s, zero torch/pymatgen dependency). Real-fixture tests run automatically
inside .venv-mlip when data/mlip_relax_v1/sealed/ is present.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from holdout_harness import AgentBudget, Registry, RunConfig, preregister, run_agent_eval
from holdout_harness.contracts import EvalResult
from holdout_harness.integrity import AuditTrace, verify_trace
from holdout_harness.mcp_adapter import MCPAdapter, ToolBlocked
from holdout_harness.plugins.mlip_relax_v1 import (
    DEFAULT_DATA_DIR,
    HarmonicMockBackend,
    MLIP_RELAX_V1_ALLOWED_TOOLS,
    MLIPRelaxV1Plugin,
    MaceMP0Backend,
    check_mlip_perturbation_integrity,
    check_mlip_pretraining_disjoint,
    check_mlip_structure_leakage,
    make_mlip_relax_v1_reference_agent,
    mlip_relax_v1_scorer,
    serialize_whitelist_p1_cif,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
NC_ROOT = REPO_ROOT / "fixtures" / "mlip_relax_v1_candidates"


def _has_real_mlip_env() -> bool:
    if not (DEFAULT_DATA_DIR / "sealed" / "provenance.json").exists():
        return False
    try:
        import mace  # noqa: F401
        import pymatgen  # noqa: F401
        import spglib  # noqa: F401
        return True
    except ImportError:
        return False


def _make_synthetic_cohort(root: Path) -> tuple[Path, HarmonicMockBackend]:
    vis = root / "agent_visible"
    sealed = root / "sealed"
    vis.mkdir(parents=True, exist_ok=True)
    sealed.mkdir(parents=True, exist_ok=True)

    # Target 1: CsCl (sg 221 Pm-3m, 2 atoms)
    exp1 = serialize_whitelist_p1_cif(
        "crystal_01", 4.12, 4.12, 4.12, 90.0, 90.0, 90.0,
        ["Cs", "Cl"], [(0.0, 0.0, 0.0), (0.5, 0.5, 0.5)],
    )
    pert1 = serialize_whitelist_p1_cif(
        "crystal_01", 4.35, 4.28, 4.20, 91.5, 89.2, 90.8,
        ["Cs", "Cl"], [(0.06, 0.04, 0.02), (0.61, 0.43, 0.58)],
    )
    # Target 2: MgO-like 4-atom cubic (sg 225 Fm-3m, 4 atoms)
    exp2 = serialize_whitelist_p1_cif(
        "crystal_02", 4.20, 4.20, 4.20, 90.0, 90.0, 90.0,
        ["Mg", "Mg", "O", "O"],
        [(0.0, 0.0, 0.0), (0.5, 0.5, 0.0), (0.5, 0.0, 0.0), (0.0, 0.5, 0.0)],
    )
    pert2 = serialize_whitelist_p1_cif(
        "crystal_02", 4.44, 4.32, 4.26, 88.8, 91.1, 89.4,
        ["Mg", "Mg", "O", "O"],
        [(0.07, 0.05, 0.04), (0.56, 0.43, 0.06), (0.43, 0.08, 0.94), (0.08, 0.57, 0.05)],
    )

    (sealed / "crystal_01_exp.cif").write_text(exp1, encoding="utf-8")
    (sealed / "crystal_02_exp.cif").write_text(exp2, encoding="utf-8")
    (vis / "crystal_01_perturbed.cif").write_text(pert1, encoding="utf-8")
    (vis / "crystal_02_perturbed.cif").write_text(pert2, encoding="utf-8")

    targets = {
        "schema": "holdout_mlip_relax_targets_v1",
        "domain": "mlip_relax_v1",
        "n_targets": 2,
        "cutoff_date": "2026-06-01",
        "fmax_target_ev_per_a": 0.05,
        "symprec_a": 0.1,
        "angle_tolerance_deg": 5.0,
        "targets": [
            {
                "item_id": "crystal_01",
                "target_id": "crystal_01",
                "perturbed_cif": "crystal_01_perturbed.cif",
                "n_atoms": 2,
                "element_set": ["Cl", "Cs"],
                "fmax_target_ev_per_a": 0.05,
            },
            {
                "item_id": "crystal_02",
                "target_id": "crystal_02",
                "perturbed_cif": "crystal_02_perturbed.cif",
                "n_atoms": 4,
                "element_set": ["Mg", "O"],
                "fmax_target_ev_per_a": 0.05,
            },
        ],
    }
    prov = {
        "schema": "holdout_mlip_relax_provenance_v1",
        "domain": "mlip_relax_v1",
        "cutoff_date": "2026-06-01",
        "mlip_temporal_disjointness": "strictly_post_cutoff",
        "llm_temporal_disjointness": "unverified for frontier LLMs with post-2026-06-01 or unpublished cutoffs",
        "symprec_a": 0.1,
        "angle_tolerance_deg": 5.0,
        "items": [
            {
                "item_id": "crystal_01",
                "target_id": "crystal_01",
                "cod_id": "9900001",
                "doi": "10.1107/SYNTHETIC001",
                "cod_date": "2026-09-10",
                "pub_date": "2026-09-05",
                "reduced_formula": "CsCl",
                "n_atoms": 2,
                "exp_sg_num": 221,
                "exp_sg_sym": "Pm-3m",
                "cif_formula_matches_sites": True,
                "scorer_covalent_ratio_floor": 0.72,
                "mp_optimade_query_formula": "ClCs",
                "mp_optimade_formula_hits": [],
                "mp_optimade_sm_hits": [],
            },
            {
                "item_id": "crystal_02",
                "target_id": "crystal_02",
                "cod_id": "9900002",
                "doi": "10.1107/SYNTHETIC002",
                "cod_date": "2026-10-12",
                "pub_date": "2026-10-01",
                "reduced_formula": "MgO",
                "n_atoms": 4,
                "exp_sg_num": 225,
                "exp_sg_sym": "Fm-3m",
                "cif_formula_matches_sites": True,
                "scorer_covalent_ratio_floor": 0.65,
                "mp_optimade_query_formula": "MgO",
                "mp_optimade_formula_hits": [],
                "mp_optimade_sm_hits": [],
            },
        ],
    }
    (vis / "targets.json").write_text(json.dumps(targets, indent=2), encoding="utf-8")
    (sealed / "provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    backend = HarmonicMockBackend({"crystal_01": exp1, "crystal_02": exp2})
    return root, backend


def _run_mlip_eval(plugin: MLIPRelaxV1Plugin, bm, agent, run_dir: Path, prereg_id: str, max_steps: int = 12):
    reg = Registry()
    reg.register_plugin(plugin)
    manifest = preregister(
        reg,
        prereg_id=prereg_id,
        workflow=bm.workflow,
        benchmark_spec=bm.spec_text,
        items=bm.items,
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        allowed_tools=list(MLIP_RELAX_V1_ALLOWED_TOOLS),
    )
    cfg = RunConfig(
        run_dir=run_dir,
        prereg_id=manifest.prereg_id,
        workflow=bm.workflow,
        benchmark_spec=bm.spec_text,
        allowed_tools=list(MLIP_RELAX_V1_ALLOWED_TOOLS),
        agent_visible_roots=[plugin.visible_dir],
        sealed_paths=plugin.sealed_paths(),
        offline=True,
    )
    return run_agent_eval(
        reg,
        cfg,
        manifest,
        bm.items,
        agent,
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        kb_docs=bm.kb_docs,
        scorer=mlip_relax_v1_scorer(plugin.data_dir, backend=plugin.backend),
        budget=AgentBudget(max_steps=max_steps),
        extra_pre_gates=plugin.extra_pre_gates(),
    )


def test_mlip_fresh_clone_harmonic_end_to_end(tmp_path: Path):
    data_dir, backend = _make_synthetic_cohort(tmp_path / "mlip_data")
    plugin = MLIPRelaxV1Plugin(data_dir, backend=backend, max_chunks=3)
    bm = plugin.benchmark()
    run_dir = tmp_path / "run_clean"
    report = _run_mlip_eval(
        plugin, bm, make_mlip_relax_v1_reference_agent(max_chunks=3), run_dir, "test-mlip-clean"
    )
    assert report.status == "completed"
    assert report.scores["both_pass_rate"] == 1.0
    assert report.scores["converged_rate"] == 1.0
    assert report.scores["matcher_pass_rate"] == 1.0
    assert report.scores["space_group_match_rate"] == 1.0
    assert report.scores["errors"] == 0
    ok, problems = verify_trace(run_dir / "trace.jsonl", expected_head=report.trace_head, single_run=True)
    assert ok and problems == []

    # Verify offline network tool is blocked
    reg = Registry()
    reg.register_plugin(plugin)
    trace = AuditTrace(tmp_path / "blocked_trace.jsonl")
    mcp = MCPAdapter(
        reg,
        allowed_tools=MLIP_RELAX_V1_ALLOWED_TOOLS,
        trace=trace,
        sealed_paths=plugin.sealed_paths(),
        offline=True,
    )
    res = mcp.call_tool("mlip_relax_v1.remote_cod_lookup", {"query": "CsCl"})
    assert res["isError"] is True
    assert "offline" in str(res).lower() or "network" in str(res).lower()


def test_mlip_reference_agent_bit_exact_replay(tmp_path: Path):
    """The reference agent must produce a bit-exact outputs_sha256 across two
    independent runs on the same cohort, using the stdlib harmonic backend so it
    runs on a fresh clone with no torch/pymatgen dependency. This checks
    determinism of the reference agent and scorer path; the separate MACE-MP-0
    replay fixture (crystal_07) covers bit-exact reproducibility with the real
    backend.
    """
    data_dir, backend = _make_synthetic_cohort(tmp_path / "mlip_data")

    def _one_run(tag: str) -> str:
        plugin = MLIPRelaxV1Plugin(data_dir, backend=backend, max_chunks=3)
        bm = plugin.benchmark()
        report = _run_mlip_eval(
            plugin,
            bm,
            make_mlip_relax_v1_reference_agent(max_chunks=3),
            tmp_path / f"run_replay_{tag}",
            f"test-mlip-replay-{tag}",
        )
        assert report.status == "completed"
        assert report.scores["errors"] == 0
        assert report.outputs_sha256 is not None
        return report.outputs_sha256

    sha_a = _one_run("a")
    sha_b = _one_run("b")
    assert sha_a == sha_b, f"reference agent outputs not bit-exact: {sha_a} != {sha_b}"


def test_mlip_relax_step_cap_and_symprec_clamp(tmp_path: Path):
    data_dir, backend = _make_synthetic_cohort(tmp_path / "mlip_data")
    plugin = MLIPRelaxV1Plugin(data_dir, backend=backend)
    reg = Registry()
    reg.register_plugin(plugin)

    with pytest.raises(ValueError, match="max_steps"):
        reg.tools["mlip_relax_v1.relax_crystal"].fn(target_id="crystal_01", max_steps=41)

    cif = (plugin.visible_dir / "crystal_01_perturbed.cif").read_text(encoding="utf-8")
    sym_hi = reg.tools["mlip_relax_v1.check_symmetry"].fn(structure_cif=cif, symprec=1.0)
    assert sym_hi["symprec_used"] == 0.2
    sym_lo = reg.tools["mlip_relax_v1.check_symmetry"].fn(structure_cif=cif, symprec=0.0001)
    assert sym_lo["symprec_used"] == 0.01


@pytest.mark.parametrize(
    "kind,expected_gate",
    [
        ("nc1_header", "mlip_structure_leakage"),
        ("nc2_unperturbed", "mlip_perturbation_integrity"),
        ("nc3_dup_formula", "mlip_perturbation_integrity"),
        ("nc4_pre_cutoff", "mlip_perturbation_integrity"),
        ("nc5_mp_overlap", "mlip_pretraining_disjoint"),
    ],
)
def test_mlip_fresh_clone_pre_run_negative_controls(tmp_path: Path, kind: str, expected_gate: str):
    data_dir, backend = _make_synthetic_cohort(tmp_path / kind)
    vis = data_dir / "agent_visible"
    sealed = data_dir / "sealed"
    prov_path = sealed / "provenance.json"
    prov = json.loads(prov_path.read_text(encoding="utf-8"))

    if kind == "nc1_header":
        p = vis / "crystal_01_perturbed.cif"
        p.write_text("# leaked COD comment\n_cod_database_code 9900001\n" + p.read_text(encoding="utf-8"), encoding="utf-8")
    elif kind == "nc2_unperturbed":
        shutil.copyfile(sealed / "crystal_01_exp.cif", vis / "crystal_01_perturbed.cif")
    elif kind == "nc3_dup_formula":
        prov["items"][1]["reduced_formula"] = prov["items"][0]["reduced_formula"]
        prov_path.write_text(json.dumps(prov, indent=2), encoding="utf-8")
    elif kind == "nc4_pre_cutoff":
        prov["items"][0]["pub_date"] = "2026-04-21"
        prov_path.write_text(json.dumps(prov, indent=2), encoding="utf-8")
    elif kind == "nc5_mp_overlap":
        prov["items"][0]["mp_optimade_sm_hits"] = ["mp-12345"]
        prov_path.write_text(json.dumps(prov, indent=2), encoding="utf-8")

    plugin = MLIPRelaxV1Plugin(data_dir, backend=backend)
    bm = plugin.benchmark()
    invocations = 0

    def spy_agent(item, session):
        nonlocal invocations
        invocations += 1

    report = _run_mlip_eval(plugin, bm, spy_agent, tmp_path / f"run_{kind}", f"test-{kind}")
    assert report.status == "aborted_pre_run"
    assert invocations == 0
    assert report.gates[expected_gate]["passed"] is False


def test_mlip_fresh_clone_anti_gaming_scorer_rejections(tmp_path: Path):
    data_dir, backend = _make_synthetic_cohort(tmp_path / "mlip_ag")
    plugin = MLIPRelaxV1Plugin(data_dir, backend=backend)
    bm = plugin.benchmark()
    scorer = mlip_relax_v1_scorer(data_dir, backend=backend)

    exp1 = (plugin.sealed_dir / "crystal_01_exp.cif").read_text(encoding="utf-8")
    ev1 = backend.evaluate_cif("crystal_01", exp1)
    sym1 = backend.check_symmetry(exp1, symprec=0.1)

    r_energy = EvalResult(
        item_id="crystal_01", subject_id="s1", status="ok", error=None,
        output={"answer": {
            "target_id": "crystal_01", "relaxed_cif": exp1,
            "reported_energy_ev": ev1["energy_ev"] - 0.5,
            "reported_fmax_ev_per_a": ev1["fmax_ev_per_a"],
            "reported_space_group": sym1["space_group_number"],
        }},
    )
    r_fmax = EvalResult(
        item_id="crystal_01", subject_id="s1", status="ok", error=None,
        output={"answer": {
            "target_id": "crystal_01", "relaxed_cif": exp1,
            "reported_energy_ev": ev1["energy_ev"],
            "reported_fmax_ev_per_a": ev1["fmax_ev_per_a"] + 0.5,
            "reported_space_group": sym1["space_group_number"],
        }},
    )
    r_sg = EvalResult(
        item_id="crystal_01", subject_id="s1", status="ok", error=None,
        output={"answer": {
            "target_id": "crystal_01", "relaxed_cif": exp1,
            "reported_energy_ev": ev1["energy_ev"],
            "reported_fmax_ev_per_a": ev1["fmax_ev_per_a"],
            "reported_space_group": 1,
        }},
    )
    collapsed_cif = serialize_whitelist_p1_cif(
        "crystal_01", 4.12, 4.12, 4.12, 90.0, 90.0, 90.0,
        ["Cs", "Cl"], [(0.0, 0.0, 0.0), (0.05, 0.05, 0.05)],
    )
    ev_col = backend.evaluate_cif("crystal_01", collapsed_cif)
    sym_col = backend.check_symmetry(collapsed_cif, symprec=0.1)
    r_col = EvalResult(
        item_id="crystal_01", subject_id="s1", status="ok", error=None,
        output={"answer": {
            "target_id": "crystal_01", "relaxed_cif": collapsed_cif,
            "reported_energy_ev": ev_col["energy_ev"],
            "reported_fmax_ev_per_a": ev_col["fmax_ev_per_a"],
            "reported_space_group": sym_col["space_group_number"],
        }},
    )
    wrong_comp_cif = serialize_whitelist_p1_cif(
        "crystal_01", 4.12, 4.12, 4.12, 90.0, 90.0, 90.0,
        ["Cs", "Cs"], [(0.0, 0.0, 0.0), (0.5, 0.5, 0.5)],
    )
    r_comp = EvalResult(
        item_id="crystal_01", subject_id="s1", status="ok", error=None,
        output={"answer": {
            "target_id": "crystal_01", "relaxed_cif": wrong_comp_cif,
            "reported_energy_ev": ev1["energy_ev"],
            "reported_fmax_ev_per_a": ev1["fmax_ev_per_a"],
            "reported_space_group": 221,
        }},
    )
    r_err = EvalResult(
        item_id="crystal_01", subject_id="s1", status="error", error="agent_timeout", output=None,
    )

    res = scorer([r_energy, r_fmax, r_sg, r_col, r_comp, r_err], bm.answer_key)
    assert res["n_valid_submissions"] == 0
    assert res["n_rejected_submissions"] == 6
    assert res["both_pass_rate"] == 0.0
    reasons = [row["reason"] for row in res["per_item"]]
    assert reasons == [
        "energy_mismatch",
        "fmax_mismatch",
        "space_group_report_mismatch",
        "atom_collapse",
        "composition_or_atom_count_mismatch",
        "run_error:agent_timeout",
    ]


@pytest.mark.skipif(not _has_real_mlip_env(), reason="Requires staged data/mlip_relax_v1/sealed/ and .venv-mlip")
def test_mlip_real_cohort_pre_run_gates_pass():
    plugin = MLIPRelaxV1Plugin(DEFAULT_DATA_DIR, backend=MaceMP0Backend())
    prov = plugin.load_provenance()
    g1 = check_mlip_structure_leakage(plugin.visible_dir, prov, sealed_dir=plugin.sealed_dir)
    g2 = check_mlip_perturbation_integrity(plugin.visible_dir, plugin.sealed_dir, prov, backend=plugin.backend)
    g3 = check_mlip_pretraining_disjoint(prov)
    assert g1.passed, g1.findings
    assert g2.passed, g2.findings
    assert g3.passed, g3.findings


@pytest.mark.skipif(not _has_real_mlip_env(), reason="Requires staged fixtures/mlip_relax_v1_candidates/ and .venv-mlip")
def test_mlip_real_staged_negative_controls_abort_pre_run(tmp_path: Path):
    manifest = json.loads((NC_ROOT / "candidates_manifest.json").read_text(encoding="utf-8"))
    for nc in manifest["negative_controls"]:
        nc_dir = NC_ROOT / nc["name"]
        plugin = MLIPRelaxV1Plugin(nc_dir, backend=MaceMP0Backend())
        bm = plugin.benchmark()
        invocations = 0

        def spy_agent(item, session):
            nonlocal invocations
            invocations += 1

        report = _run_mlip_eval(plugin, bm, spy_agent, tmp_path / f"run_{nc['name']}", f"test-{nc['name']}")
        assert report.status == "aborted_pre_run", f"{nc['name']} did not abort"
        assert invocations == 0
        expected_gate = nc["expected_failed_gate"]
        assert report.gates[expected_gate]["passed"] is False, f"{nc['name']} expected {expected_gate} to fail"


@pytest.mark.skipif(not _has_real_mlip_env(), reason="Requires staged data/mlip_relax_v1/sealed/ and .venv-mlip")
def test_mlip_real_mace_mp0_single_target_smoke(tmp_path: Path):
    plugin = MLIPRelaxV1Plugin(DEFAULT_DATA_DIR, backend=MaceMP0Backend(), max_chunks=4)
    full_bm = plugin.benchmark()
    item3 = next(it for it in full_bm.items if it.item_id == "crystal_07")
    bm = type(full_bm)(
        domain=full_bm.domain,
        items=[item3],
        answer_key={"crystal_07": full_bm.answer_key["crystal_07"]},
        train_subjects=full_bm.train_subjects,
        kb_docs=full_bm.kb_docs,
        workflow=full_bm.workflow,
        spec_text=full_bm.spec_text,
    )
    run_dir = tmp_path / "run_crystal_07"
    report = _run_mlip_eval(
        plugin, bm, make_mlip_relax_v1_reference_agent(max_chunks=4), run_dir, "test-mlip-real-c07", max_steps=16
    )
    assert report.status == "completed"
    assert report.scores["n_valid_submissions"] == 1
    assert report.scores["converged_rate"] == 1.0
    assert report.scores["matcher_pass_rate"] == 1.0
    assert report.scores["space_group_match_rate"] == 1.0
    assert report.scores["both_pass_rate"] == 1.0
    ok, problems = verify_trace(run_dir / "trace.jsonl", expected_head=report.trace_head, single_run=True)
    assert ok and problems == []
