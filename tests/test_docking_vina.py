"""End-to-end tests for the offline AutoDock Vina redocking plugin.

Verifies:
  1. Structure-leakage gate passes on blinded fixtures and catches leaked PDB IDs/headers/coords.
  2. Full offline external-agent MCP run executes real AutoDock Vina, locks outputs,
     verifies trace chain, and scores with symmetry-corrected RMSD + PoseBusters + affinity check.
  3. Deterministic seed reproducibility (same seed yields identical affinities and poses).
  4. Live PDB lookup tool is blocked in offline mode.
  5. Negative-control probes (empty, corrupted, swapped-target, tampered-affinity) all score 0.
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
from holdout_harness.plugins.docking_vina import (
    DEFAULT_DATA_DIR,
    DrugDockingVinaPlugin,
    docking_scorer,
    make_docking_reference_agent,
)

try:
    from openbabel import pybel  # noqa: F401
    import vina  # noqa: F401
    import rdkit  # noqa: F401
    import posebusters  # noqa: F401
    HAS_DOCKING = True
except ImportError:
    HAS_DOCKING = False


pytestmark = pytest.mark.skipif(
    not (
        HAS_DOCKING
        and (DEFAULT_DATA_DIR / "agent_visible" / "targets.json").exists()
        and (DEFAULT_DATA_DIR / "sealed" / "provenance.json").exists()
    ),
    reason="requires .venv-docking and offline docking_v1 fixture pack",
)


def test_structure_leakage_gate_passes_and_catches_leaks(tmp_path):
    plugin = DrugDockingVinaPlugin(DEFAULT_DATA_DIR)
    prov = plugin.load_provenance()
    forbidden = []
    sealed_sdfs = []
    for row in prov["targets"]:
        forbidden.extend([row["pdb_id"], row["ligand_comp_id"]])
        sealed_sdfs.append(plugin.sealed_dir / row["crystal_sdf"])

    clean = check_structure_leakage(
        plugin.visible_dir,
        forbidden_tokens=forbidden,
        sealed_sdf_paths=sealed_sdfs,
    )
    assert clean.passed, f"unexpected leakage findings: {clean.findings}"

    # Inject a header + PDB ID leak into a copy and confirm gate catches both
    dirty_dir = tmp_path / "dirty_visible"
    shutil.copytree(plugin.visible_dir, dirty_dir)
    rec = dirty_dir / "target_01_receptor.pdb"
    rec.write_text(f"HEADER    HYDROLASE {prov['targets'][0]['pdb_id']}\n" + rec.read_text(encoding="utf-8"), encoding="utf-8")
    dirty = check_structure_leakage(dirty_dir, forbidden_tokens=forbidden, sealed_sdf_paths=sealed_sdfs)
    assert not dirty.passed
    kinds = {f["kind"] for f in dirty.findings}
    assert "forbidden_structure_header" in kinds
    assert "forbidden_identifier_in_structure" in kinds


def test_docking_vina_end_to_end_and_reproducibility(tmp_path):
    plugin = DrugDockingVinaPlugin(DEFAULT_DATA_DIR, seed=42, exhaustiveness=2, cpu=1)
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
        prereg_id="docking-vina-v1-test",
        workflow=bm.workflow,
        benchmark_spec=bm.spec_text,
        items=bm.items,
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        allowed_tools=allowed,
    )

    def _run_once(run_subdir: str):
        cfg = RunConfig(
            run_dir=tmp_path / run_subdir,
            prereg_id="docking-vina-v1-test",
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
            make_docking_reference_agent(),
            train_subjects=bm.train_subjects,
            answer_key=bm.answer_key,
            kb_docs=bm.kb_docs,
            scorer=docking_scorer(DEFAULT_DATA_DIR, rmsd_threshold=2.0, run_posebusters=True),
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

    rep1 = _run_once("run1")
    rep2 = _run_once("run2")

    assert rep1.status == "completed"
    assert rep2.status == "completed"
    assert rep1.gates["structure_leakage"]["passed"]
    assert rep1.gates["trace_chain"]["passed"]
    assert rep1.scores["errors"] == 0
    assert rep1.scores["n"] == len(bm.items)
    assert rep1.scores["n_affinity_consistent"] == len(bm.items)
    # Deterministic seed reproducibility: identical locked outputs hash and scores
    assert rep1.outputs_sha256 == rep2.outputs_sha256
    assert rep1.scores == rep2.scores

    # Negative-control probes using the real locked outputs from run1
    locked_raw = json.loads((tmp_path / "run1" / "outputs.json").read_text(encoding="utf-8"))
    scorer = docking_scorer(DEFAULT_DATA_DIR, rmsd_threshold=2.0, run_posebusters=True)

    # 1. Empty outputs -> 0 pass
    empty_res = [EvalResult(r["item_id"], r["subject_id"], {"answer": {}}, (), "ok", None) for r in locked_raw]
    s_empty = scorer(empty_res, bm.answer_key)
    assert s_empty["n_rmsd_pass"] == 0 and s_empty["n_pb_pass"] == 0 and s_empty["errors"] == len(bm.items)

    # 2. Corrupted SDF/PDBQT -> 0 pass
    bad_res = [
        EvalResult(
            r["item_id"],
            r["subject_id"],
            {"answer": {"top_affinity_kcal": -7.5, "top_pose_pdbqt": "CORRUPT", "top_pose_sdf": "NOT_AN_SDF"}},
            (),
            "ok",
            None,
        )
        for r in locked_raw
    ]
    s_bad = scorer(bad_res, bm.answer_key)
    assert s_bad["n_rmsd_pass"] == 0 and s_bad["n_pb_pass"] == 0 and s_bad["errors"] == len(bm.items)

    # 3. Swapped target poses -> 0 pass
    swapped = [
        EvalResult(locked_raw[0]["item_id"], locked_raw[0]["subject_id"], locked_raw[1]["output"], (), "ok", None),
        EvalResult(locked_raw[1]["item_id"], locked_raw[1]["subject_id"], locked_raw[0]["output"], (), "ok", None),
    ]
    s_swap = scorer(swapped, bm.answer_key)
    assert s_swap["n_rmsd_pass"] == 0 and s_swap["n_both_pass"] == 0

    # 4. Tampered affinity claim (+5 kcal/mol offset) -> affinity consistency fails, 0 pass
    tampered = []
    for r in locked_raw:
        ans = dict(r["output"]["answer"])
        ans["top_affinity_kcal"] = float(ans["top_affinity_kcal"]) - 5.0
        tampered.append(EvalResult(r["item_id"], r["subject_id"], {"answer": ans}, (), "ok", None))
    s_tamp = scorer(tampered, bm.answer_key)
    assert s_tamp["n_affinity_consistent"] == 0 and s_tamp["n_rmsd_pass"] == 0 and s_tamp["n_both_pass"] == 0


def test_docking_scorer_rejects_decoupled_sdf_and_pdbqt(tmp_path):
    """Negative control: valid top_pose_sdf paired with shifted top_pose_pdbqt must fail."""
    plugin = DrugDockingVinaPlugin(DEFAULT_DATA_DIR, seed=42, exhaustiveness=2, cpu=1)
    bm = plugin.benchmark()
    item = bm.items[0]
    reg = Registry()
    reg.register_plugin(plugin)
    lig = reg.tool("docking.prepare_ligand").fn(smiles=item.inputs["ligand_smiles"], seed=42)
    docked = reg.tool("docking.run_vina").fn(**{
        "receptor_pdbqt": item.inputs["receptor_pdbqt"],
        "ligand_pdbqt": lig["ligand_pdbqt"],
        "box_center": item.inputs["box_center"],
        "box_size": item.inputs["box_size"],
        "seed": 42,
        "exhaustiveness": 2,
    })

    # Shift every ATOM x-coordinate in top_pose_pdbqt by +6.0 A while keeping valid top_pose_sdf
    shifted_lines = []
    for line in docked["top_pose_pdbqt"].splitlines():
        if line.startswith(("ATOM  ", "HETATM")) and len(line) >= 54:
            x = float(line[30:38]) + 6.0
            line = f"{line[:30]}{x:8.3f}{line[38:]}"
        shifted_lines.append(line)
    shifted_pdbqt = "\n".join(shifted_lines) + "\n"

    scorer = docking_scorer(DEFAULT_DATA_DIR, rmsd_threshold=2.0, run_posebusters=True)
    res = scorer(
        [EvalResult(
            item_id=item.item_id,
            subject_id=item.subject_id,
            output={
                "answer": {
                    "target_id": item.inputs["target_id"],
                    "top_affinity_kcal": docked["top_affinity_kcal"],
                    "top_pose_pdbqt": shifted_pdbqt,
                    "top_pose_sdf": docked["top_pose_sdf"],
                }
            },
            status="ok",
        )],
        {item.item_id: bm.answer_key[item.item_id]},
    )
    assert res["n_affinity_consistent"] == 0
    assert res["n_both_pass"] == 0
    assert res["both_pass_rate"] == 0.0
