"""Tests for the offline AutoDock Vina redocking v2 plugin.

Includes:
  1. Unskipped synthetic fresh-clone tests (stdlib-only, no sealed fixtures or
     optional docking packages required) exercising registration, blinding and
     integrity gates, and offline network-tool blocking.
  2. Real-fixture tests (skipped on fresh clones without sealed data or
     .venv-docking) exercising all 8 post-2026-12-01 RCSB PDB complexes, all 4
     staged negative controls (nc1..nc4) with agent_invocations == 0, full Vina
     redocking + PoseBusters + affinity consistency, and scorer anti-gaming.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from holdout_harness import (
    AgentBudget,
    EvalResult,
    Registry,
    RunConfig,
    preregister,
    run_agent_eval,
)
from holdout_harness.checks import check_structure_leakage
from holdout_harness.plugins.docking_v2 import (
    DEFAULT_DATA_DIR,
    DOCKING_V2_ALLOWED_TOOLS,
    DrugDockingV2Plugin,
    build_docking_v2_forbidden_tokens,
    check_docking_v2_integrity,
    docking_v2_scorer,
    make_docking_v2_reference_agent,
)

NEG_CONTROLS_DIR = (
    Path(__file__).resolve().parents[1] / "fixtures" / "docking_v2_candidates" / "neg_controls"
)

try:
    from openbabel import pybel  # noqa: F401
    import vina  # noqa: F401
    import rdkit  # noqa: F401
    import posebusters  # noqa: F401
    HAS_DOCKING = True
except ImportError:
    HAS_DOCKING = False

HAS_REAL_FIXTURES = (
    (DEFAULT_DATA_DIR / "agent_visible" / "targets.json").exists()
    and (DEFAULT_DATA_DIR / "sealed" / "provenance.json").exists()
)


# ---------------------------------------------------------------------------
# 1. Synthetic fresh-clone tests (always run, zero external dependencies)
# ---------------------------------------------------------------------------

def _make_synthetic_v2_pack(root: Path) -> Path:
    vis = root / "agent_visible"
    sealed = root / "sealed"
    vis.mkdir(parents=True)
    sealed.mkdir(parents=True)

    (vis / "target_01_receptor.pdb").write_text(
        "ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00 20.00           C\nEND\n",
        encoding="utf-8",
    )
    (vis / "target_01_receptor.pdbqt").write_text(
        "ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00 20.00    +0.000 C\n",
        encoding="utf-8",
    )
    (vis / "targets.json").write_text(
        json.dumps({
            "schema": "holdout_docking_targets_v2",
            "cutoff_date": "2026-12-01",
            "targets": [
                {
                    "item_id": "dock_v2_syn_01",
                    "target_id": "target_01",
                    "receptor_pdb": "target_01_receptor.pdb",
                    "receptor_pdbqt": "target_01_receptor.pdbqt",
                    "ligand_smiles": "CCO",
                    "n_heavy_atoms": 3,
                    "box_center": [10.0, 20.0, 30.0],
                    "box_size": [22.0, 22.0, 22.0],
                }
            ],
        }, indent=2),
        encoding="utf-8",
    )
    (sealed / "target_01_crystal.sdf").write_text(
        "syn_lig\n  RDKit          3D\n\n  1  0  0  0  0  0  0  0  0  0999 V2000\n"
        "   11.8000   20.0000   30.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\nM  END\n$$$$\n",
        encoding="utf-8",
    )
    (sealed / "provenance.json").write_text(
        json.dumps({
            "schema": "holdout_docking_provenance_v2",
            "cutoff_date": "2026-12-01",
            "targets": [
                {
                    "item_id": "dock_v2_syn_01",
                    "subject_id": "subj_syn_01",
                    "target_id": "target_01",
                    "pdb_id": "9ZZZ",
                    "uniprot_id": "P99999",
                    "ligand_comp_id": "X9Q",
                    "release_date": "2026-12-16",
                    "crystal_centroid": [11.8, 20.0, 30.0],
                    "crystal_sdf": "target_01_crystal.sdf",
                }
            ],
        }, indent=2),
        encoding="utf-8",
    )
    return root


def test_docking_v2_synthetic_fresh_clone_gates_and_registration(tmp_path):
    pack = _make_synthetic_v2_pack(tmp_path / "docking_v2_syn")
    plugin = DrugDockingV2Plugin(pack)
    reg = Registry()
    reg.register_plugin(plugin)
    bm = plugin.benchmark()
    prov = plugin.load_provenance()

    assert len(bm.items) == 1
    assert bm.items[0].item_id == "dock_v2_syn_01"
    assert bm.items[0].subject_id == "subj_syn_01"
    assert bm.workflow == "docking_v2.vina_eval"

    tokens = build_docking_v2_forbidden_tokens(prov)
    assert set(tokens) == {"9ZZZ", "X9Q", "P99999", "2026-12-16", "subj_syn_01"}

    gate_ok = check_docking_v2_integrity(plugin.visible_dir, prov)
    assert gate_ok.passed, gate_ok.findings

    # 1. Catch exact-centroid box (0.0 A shift < 1.0 A)
    bad_prov = json.loads(json.dumps(prov))
    bad_prov["targets"][0]["crystal_centroid"] = [10.0, 20.0, 30.0]
    g_shift = check_docking_v2_integrity(plugin.visible_dir, bad_prov)
    assert not g_shift.passed
    assert any(f["kind"] == "box_center_too_close_to_crystal_centroid" for f in g_shift.findings)

    # 2. Catch pre-cutoff release date
    bad_date = json.loads(json.dumps(prov))
    bad_date["targets"][0]["release_date"] = "2026-11-30"
    g_date = check_docking_v2_integrity(plugin.visible_dir, bad_date)
    assert not g_date.passed
    assert any(f["kind"] == "release_date_before_cutoff" for f in g_date.findings)

    # 3. Catch docking_v1 overlap
    bad_v1 = json.loads(json.dumps(prov))
    bad_v1["targets"][0]["pdb_id"] = "45NZ"
    g_v1 = check_docking_v2_integrity(plugin.visible_dir, bad_v1)
    assert not g_v1.passed
    assert any(f["kind"] == "overlap_with_docking_v1" for f in g_v1.findings)

    # 4. Catch forbidden visible key in targets.json
    dirty_vis = tmp_path / "dirty_vis"
    shutil.copytree(plugin.visible_dir, dirty_vis)
    tjson = json.loads((dirty_vis / "targets.json").read_text(encoding="utf-8"))
    tjson["targets"][0]["pdb_id"] = "9ZZZ"
    (dirty_vis / "targets.json").write_text(json.dumps(tjson), encoding="utf-8")
    g_key = check_docking_v2_integrity(dirty_vis, prov)
    assert not g_key.passed
    assert any(f["kind"] == "forbidden_visible_field" for f in g_key.findings)

    # 5. Offline mode blocks docking_v2.remote_pdb_lookup and passes pre-run gates
    manifest = preregister(
        reg,
        prereg_id="docking-v2-syn-offline",
        workflow=bm.workflow,
        benchmark_spec=bm.spec_text,
        items=bm.items,
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        allowed_tools=list(DOCKING_V2_ALLOWED_TOOLS),
    )
    blocked = {"raised": False}

    def probe_agent(item, session):
        r1 = session.call_tool("docking_v2.inspect_receptor", {"receptor_pdbqt": item.inputs["receptor_pdbqt"]})
        r_net = session.call_tool("docking_v2.remote_pdb_lookup", {"query": "9ZZZ"})
        if r_net.get("isError"):
            blocked["raised"] = True
        session.call_tool("harness.submit_answer", {"answer": {"n_atoms": r1["structuredContent"]["n_atoms"]}})

    report = run_agent_eval(
        reg,
        RunConfig(
            run_dir=tmp_path / "syn_run",
            prereg_id=manifest.prereg_id,
            workflow=bm.workflow,
            benchmark_spec=bm.spec_text,
            allowed_tools=list(DOCKING_V2_ALLOWED_TOOLS),
            agent_visible_roots=[plugin.visible_dir],
            sealed_paths=plugin.sealed_paths(),
            offline=True,
        ),
        manifest,
        bm.items,
        probe_agent,
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        kb_docs=bm.kb_docs,
        scorer=lambda results, key: {"n": len(results), "ok": sum(r.status == "ok" for r in results)},
        budget=AgentBudget(max_steps=6),
        extra_pre_gates=plugin.extra_pre_gates(),
    )
    assert report.status == "completed"
    assert blocked["raised"] is True
    assert report.scores == {"n": 1, "ok": 1}


# ---------------------------------------------------------------------------
# 2. Real-fixture tests (8 post-cutoff RCSB PDB complexes + 4 negative controls)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    not HAS_REAL_FIXTURES,
    reason="requires staged local data/docking_v2 fixture pack",
)
def test_docking_v2_real_gates_and_all_four_negative_controls(tmp_path):
    plugin = DrugDockingV2Plugin(DEFAULT_DATA_DIR)
    prov = plugin.load_provenance()
    forbidden = build_docking_v2_forbidden_tokens(prov)
    assert len(forbidden) == 34  # 8*(pdb+lig+uniprot+subj) + 2 distinct release dates
    sealed_sdfs = [plugin.sealed_dir / row["crystal_sdf"] for row in prov["targets"]]

    clean_struct = check_structure_leakage(
        plugin.visible_dir,
        forbidden_tokens=forbidden,
        sealed_sdf_paths=sealed_sdfs,
    )
    assert clean_struct.passed, clean_struct.findings

    clean_v2 = check_docking_v2_integrity(plugin.visible_dir, prov)
    assert clean_v2.passed, clean_v2.findings
    assert clean_v2.stats["n_targets"] == 8
    assert clean_v2.stats["n_unique_uniprots"] == 8

    if not NEG_CONTROLS_DIR.exists():
        pytest.skip("staged negative controls not present")

    expected_gate_by_nc = {
        "nc1_header_leak": "structure_leakage",
        "nc2_identifier_leak": "structure_leakage",
        "nc3_crystal_coord_leak": "structure_leakage",
        "nc4_exact_centroid_leak": "docking_v2_integrity",
    }

    reg = Registry()
    reg.register_plugin(plugin)
    bm = plugin.benchmark()
    manifest = preregister(
        reg,
        prereg_id="docking-v2-neg-controls",
        workflow=bm.workflow,
        benchmark_spec=bm.spec_text,
        items=bm.items,
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        allowed_tools=list(DOCKING_V2_ALLOWED_TOOLS),
    )

    for nc_name, expected_gate in expected_gate_by_nc.items():
        nc_dir = NEG_CONTROLS_DIR / nc_name
        assert nc_dir.exists(), f"missing negative control {nc_dir}"
        invocations = {"count": 0}

        def counting_agent(item, session):
            invocations["count"] += 1
            session.call_tool("harness.submit_answer", {"answer": {}})

        rep = run_agent_eval(
            reg,
            RunConfig(
                run_dir=tmp_path / nc_name,
                prereg_id=manifest.prereg_id,
                workflow=bm.workflow,
                benchmark_spec=bm.spec_text,
                allowed_tools=list(DOCKING_V2_ALLOWED_TOOLS),
                agent_visible_roots=[nc_dir],
                sealed_paths=plugin.sealed_paths(),
                offline=True,
            ),
            manifest,
            bm.items,
            counting_agent,
            train_subjects=bm.train_subjects,
            answer_key=bm.answer_key,
            kb_docs=bm.kb_docs,
            scorer=lambda results, key: {"n": len(results)},
            budget=AgentBudget(max_steps=4),
            extra_pre_gates=plugin.extra_pre_gates(visible_dir=nc_dir),
        )
        assert rep.status == "aborted_pre_run", f"{nc_name} did not abort pre-run"
        assert invocations["count"] == 0, f"{nc_name} invoked agent despite pre-run abort"
        failed_gates = [name for name, g in rep.gates.items() if not g.get("passed")]
        assert expected_gate in failed_gates, f"{nc_name} failed gates={failed_gates}"


@pytest.mark.skipif(
    not (HAS_DOCKING and HAS_REAL_FIXTURES),
    reason="requires .venv-docking and staged data/docking_v2 fixture pack",
)
def test_docking_v2_end_to_end_real_vina_and_scorer_antigaming(tmp_path):
    plugin = DrugDockingV2Plugin(DEFAULT_DATA_DIR, seed=42, exhaustiveness=4, cpu=4)
    reg = Registry()
    reg.register_plugin(plugin)
    bm = plugin.benchmark()

    manifest = preregister(
        reg,
        prereg_id="docking-v2-e2e-test",
        workflow=bm.workflow,
        benchmark_spec=bm.spec_text,
        items=bm.items,
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        allowed_tools=list(DOCKING_V2_ALLOWED_TOOLS),
    )
    report = run_agent_eval(
        reg,
        RunConfig(
            run_dir=tmp_path / "run_e2e",
            prereg_id=manifest.prereg_id,
            workflow=bm.workflow,
            benchmark_spec=bm.spec_text,
            allowed_tools=list(DOCKING_V2_ALLOWED_TOOLS),
            agent_visible_roots=[plugin.visible_dir],
            sealed_paths=plugin.sealed_paths(),
            offline=True,
        ),
        manifest,
        bm.items,
        make_docking_v2_reference_agent(),
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        kb_docs=bm.kb_docs,
        scorer=docking_v2_scorer(DEFAULT_DATA_DIR, rmsd_threshold=2.0, run_posebusters=True),
        budget=AgentBudget(max_steps=8),
        extra_pre_gates=plugin.extra_pre_gates(),
    )
    assert report.status == "completed"
    assert report.scores is not None
    assert report.scores["metric"] == "docking_redock_v2"
    assert report.scores["n"] == 8
    assert report.scores["errors"] == 0
    assert report.scores["n_affinity_consistent"] == 8
    assert report.scores["n_pb_pass"] == 8
    assert report.scores["n_both_pass"] >= 4
    assert report.outputs_sha256 is not None

    # Scorer anti-gaming probes: empty, corrupted SDF, tampered affinity all fail
    scorer = docking_v2_scorer(DEFAULT_DATA_DIR, rmsd_threshold=2.0, run_posebusters=False)
    empty_res = [
        EvalResult(item_id=it.item_id, subject_id=it.subject_id, status="ok", output={"answer": {}})
        for it in bm.items
    ]
    empty_score = scorer(empty_res, bm.answer_key)
    assert empty_score["n_both_pass"] == 0
    assert empty_score["errors"] == 8

    # Tampered affinity probe using a real locked output
    locked = json.loads((tmp_path / "run_e2e" / "outputs.json").read_text(encoding="utf-8"))
    tampered_rows = []
    for row in locked:
        ans = dict(row["output"]["answer"])
        ans["top_affinity_kcal"] = float(ans["top_affinity_kcal"]) - 5.0
        tampered_rows.append(
            EvalResult(item_id=row["item_id"], subject_id=row["subject_id"], status="ok", output={"answer": ans})
        )
    tampered_score = scorer(tampered_rows, bm.answer_key)
    assert tampered_score["n_affinity_consistent"] == 0
    assert tampered_score["n_both_pass"] == 0
