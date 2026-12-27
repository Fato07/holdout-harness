"""Run the offline drug-docking-v2 holdout evaluation end to end."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from holdout_harness import AgentBudget, Registry, RunConfig, preregister, run_agent_eval
from holdout_harness.plugins.docking_v2 import (
    DEFAULT_DATA_DIR,
    DOCKING_V2_ALLOWED_TOOLS,
    DrugDockingV2Plugin,
    docking_v2_scorer,
    make_docking_v2_reference_agent,
)


def main() -> None:
    plugin = DrugDockingV2Plugin(DEFAULT_DATA_DIR, seed=42, exhaustiveness=4, cpu=4)
    reg = Registry()
    reg.register_plugin(plugin)
    bm = plugin.benchmark()

    manifest = preregister(
        reg,
        prereg_id="demo-drug-docking-v2",
        workflow=bm.workflow,
        benchmark_spec=bm.spec_text,
        items=bm.items,
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        allowed_tools=list(DOCKING_V2_ALLOWED_TOOLS),
    )

    with tempfile.TemporaryDirectory(prefix="holdout_docking_v2_") as tmp:
        cfg = RunConfig(
            run_dir=Path(tmp) / "run",
            prereg_id=manifest.prereg_id,
            workflow=bm.workflow,
            benchmark_spec=bm.spec_text,
            allowed_tools=list(DOCKING_V2_ALLOWED_TOOLS),
            agent_visible_roots=[plugin.visible_dir],
            sealed_paths=plugin.sealed_paths(),
            offline=True,
        )
        report = run_agent_eval(
            reg,
            cfg,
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
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
