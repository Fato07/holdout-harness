"""Run the offline drug-docking-vina v1 holdout evaluation end to end."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from holdout_harness import AgentBudget, Registry, RunConfig, preregister, run_agent_eval
from holdout_harness.checks import check_structure_leakage
from holdout_harness.plugins.docking_vina import (
    DEFAULT_DATA_DIR,
    DrugDockingVinaPlugin,
    docking_scorer,
    make_docking_reference_agent,
)


def main() -> None:
    plugin = DrugDockingVinaPlugin(DEFAULT_DATA_DIR, seed=42, exhaustiveness=4, cpu=4)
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
        prereg_id="demo-drug-docking-vina-v1",
        workflow=bm.workflow,
        benchmark_spec=bm.spec_text,
        items=bm.items,
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        allowed_tools=allowed,
    )

    with tempfile.TemporaryDirectory(prefix="holdout_docking_") as tmp:
        cfg = RunConfig(
            run_dir=Path(tmp) / "run",
            prereg_id=manifest.prereg_id,
            workflow=bm.workflow,
            benchmark_spec=bm.spec_text,
            allowed_tools=allowed,
            agent_visible_roots=[plugin.visible_dir],
            sealed_paths=plugin.sealed_paths(),
            offline=True,
        )
        report = run_agent_eval(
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
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
