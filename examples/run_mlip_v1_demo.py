#!/usr/bin/env python3
"""Offline reference demo runner for Holdout Eval Domain 4: mlip_relax_v1.

Run inside .venv-mlip:
  PYTHONPATH=src .venv-mlip/bin/python examples/run_mlip_v1_demo.py
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from holdout_harness import AgentBudget, Registry, RunConfig, preregister, run_agent_eval
from holdout_harness.integrity import verify_trace
from holdout_harness.plugins.mlip_relax_v1 import (
    DEFAULT_DATA_DIR,
    MLIP_RELAX_V1_ALLOWED_TOOLS,
    MLIPRelaxV1Plugin,
    MaceMP0Backend,
    make_mlip_relax_v1_reference_agent,
    mlip_relax_v1_scorer,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def run_once(run_dir: Path, *, max_chunks: int, optimizer: str, targets: list[str] | None) -> dict:
    if run_dir.exists():
        shutil.rmtree(run_dir)
    plugin = MLIPRelaxV1Plugin(DEFAULT_DATA_DIR, backend=MaceMP0Backend(), max_chunks=max_chunks, optimizer=optimizer)
    reg = Registry()
    reg.register_plugin(plugin)
    bm = plugin.benchmark()
    if targets:
        tset = set(targets)
        bm = type(bm)(
            domain=bm.domain,
            items=[it for it in bm.items if it.item_id in tset],
            answer_key={k: v for k, v in bm.answer_key.items() if k in tset},
            train_subjects=bm.train_subjects,
            kb_docs=bm.kb_docs,
            workflow=bm.workflow,
            spec_text=bm.spec_text,
        )

    manifest = preregister(
        reg,
        prereg_id="demo-mlip-relax-v1",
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
    t0 = time.time()
    report = run_agent_eval(
        reg,
        cfg,
        manifest,
        bm.items,
        make_mlip_relax_v1_reference_agent(max_chunks=max_chunks, optimizer=optimizer),
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        kb_docs=bm.kb_docs,
        scorer=mlip_relax_v1_scorer(DEFAULT_DATA_DIR, backend=plugin.backend),
        budget=AgentBudget(max_steps=max_chunks + 6),
        extra_pre_gates=plugin.extra_pre_gates(),
    )
    elapsed = round(time.time() - t0, 2)
    trace_ok, problems = verify_trace(run_dir / "trace.jsonl", expected_head=report.trace_head, single_run=True)
    return {
        "status": report.status,
        "elapsed_s": elapsed,
        "manifest_sha256": report.manifest_sha256,
        "outputs_sha256": report.outputs_sha256,
        "trace_head": report.trace_head,
        "trace_ok": trace_ok,
        "trace_problems": problems,
        "scores": report.scores,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run mlip_relax_v1 offline reference demo.")
    ap.add_argument("--max-chunks", type=int, default=6, help="Max <=40-step relax_crystal calls per target.")
    ap.add_argument("--optimizer", default="BFGS", choices=["BFGS", "LBFGS", "FIRE"])
    ap.add_argument("--targets", nargs="*", default=None, help="Optional subset of target_ids.")
    ap.add_argument("--replay", action="store_true", help="Run twice and assert bit-exact outputs_sha256 replay.")
    args = ap.parse_args()

    base_name = "mlip_relax_v1_demo" if not args.targets else "mlip_relax_v1_demo_subset"
    dir1 = REPO_ROOT / "runs" / (f"{base_name}_replay_1" if args.replay else base_name)
    out1 = run_once(dir1, max_chunks=args.max_chunks, optimizer=args.optimizer, targets=args.targets)
    print(json.dumps(out1, indent=2))
    if args.replay:
        dir2 = REPO_ROOT / "runs" / f"{base_name}_replay_2"
        out2 = run_once(dir2, max_chunks=args.max_chunks, optimizer=args.optimizer, targets=args.targets)
        bit_exact = out1["outputs_sha256"] == out2["outputs_sha256"]
        print(json.dumps({"replay_bit_exact": bit_exact, "run1_sha256": out1["outputs_sha256"], "run2_sha256": out2["outputs_sha256"]}, indent=2))
        if not bit_exact:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
