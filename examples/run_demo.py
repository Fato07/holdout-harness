"""Run the four synthetic reference domains through HoldoutRunner.

Usage: PYTHONPATH=src python3 examples/run_demo.py [output_dir]
Writes manifests, traces, locked outputs and reports under output_dir
(default: a temporary directory). Synthetic toy data only.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from holdout_harness.plugins import load_builtin_plugins
from holdout_harness.registry import Registry
from holdout_harness.runner import HoldoutRunner, RunConfig, exact_match_scorer, preregister


def main() -> int:
    out_root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix="holdout_demo_"))
    registry = Registry()
    plugins = load_builtin_plugins()
    for plugin in plugins:
        registry.register_plugin(plugin)
    ok = True
    for plugin in plugins:
        b = plugin.benchmark()
        allowed = registry.workflow_tools(b.workflow)
        manifest = preregister(registry, prereg_id=f"demo-{plugin.domain}", workflow=b.workflow,
                               benchmark_spec=b.spec_text, items=b.items, train_subjects=b.train_subjects,
                               answer_key=b.answer_key, allowed_tools=allowed)
        run_dir = out_root / plugin.domain
        run_dir.mkdir(parents=True, exist_ok=True)
        manifest.write(run_dir / "manifest.json")
        cfg = RunConfig(run_dir=run_dir, prereg_id=manifest.prereg_id, workflow=b.workflow,
                        benchmark_spec=b.spec_text, allowed_tools=allowed)
        report = HoldoutRunner(registry, cfg).run(manifest, b.items, train_subjects=b.train_subjects,
                                                  answer_key=b.answer_key, kb_docs=b.kb_docs,
                                                  scorer=exact_match_scorer())
        ok &= report.status == "completed"
        print(json.dumps({"domain": plugin.domain, "status": report.status,
                          "manifest_sha256": report.manifest_sha256, "scores": report.scores}))
    print(f"outputs in {out_root}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
