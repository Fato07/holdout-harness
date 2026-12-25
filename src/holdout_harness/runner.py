"""HoldoutRunner: execute a pre-registered workflow behind integrity gates.

Order of operations (fail closed at every gate):

  1. pre-run gates: manifest verification, path isolation, train/test subject
     overlap, KB leakage, plain-text answer diff.
  2. execution: for each holdout item, run the workflow steps (Skills calling
     Tools only through the policy-enforcing MCP adapter).
  3. lock outputs: write predictions and hash them before any scoring.
  4. post-run gates: manifest re-verification and audit trace verification.
  5. isolated scoring: the scorer callback receives the locked outputs and the
     answer key only after all outputs are locked and gates pass; it returns
     aggregate scores only.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from .checks import CheckResult, check_answer_diff, check_kb_leakage, check_subject_overlap
from .contracts import EvalItem, EvalResult, SkillContext
from .integrity import (
    AuditTrace,
    IntegrityError,
    PreRegistrationManifest,
    build_manifest,
    check_path_isolation,
    sha256_file,
    sha256_json,
    verify_manifest,
    verify_trace,
)
from .mcp_adapter import MCPAdapter
from .registry import Registry

Scorer = Callable[[Sequence[EvalResult], Mapping[str, Any]], Mapping[str, Any]]


@dataclass
class RunConfig:
    run_dir: Path
    prereg_id: str
    workflow: str
    benchmark_spec: str
    allowed_tools: list[str]
    agent_visible_roots: list[Path] = field(default_factory=list)
    sealed_paths: list[Path] = field(default_factory=list)
    dev_subjects: list[str] = field(default_factory=list)
    subject_aliases: dict[str, str] = field(default_factory=dict)
    offline: bool = True


@dataclass
class RunReport:
    status: str
    manifest_sha256: str
    gates: dict[str, dict[str, Any]]
    outputs_sha256: str | None = None
    trace_head: str | None = None
    scores: dict[str, Any] | None = None
    n_items: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "manifest_sha256": self.manifest_sha256,
            "gates": self.gates,
            "outputs_sha256": self.outputs_sha256,
            "trace_head": self.trace_head,
            "scores": self.scores,
            "n_items": self.n_items,
        }


def preregister(
    registry: Registry,
    *,
    prereg_id: str,
    workflow: str,
    benchmark_spec: str,
    items: Sequence[EvalItem],
    train_subjects: Iterable[str],
    answer_key: Mapping[str, Any],
    allowed_tools: Iterable[str],
) -> PreRegistrationManifest:
    """Create the manifest that locks the evaluation before any run."""
    return build_manifest(
        prereg_id=prereg_id,
        benchmark_spec=benchmark_spec,
        workflow_config=registry.workflow(workflow).to_config(),
        components=registry.component_records(workflow),
        holdout_item_ids=[i.item_id for i in items],
        holdout_subject_ids=[i.subject_id for i in items],
        train_subject_ids=train_subjects,
        answer_key=answer_key,
        allowed_tools=allowed_tools,
    )


class HoldoutRunner:
    def __init__(self, registry: Registry, config: RunConfig) -> None:
        self.registry = registry
        self.config = config

    # -- helpers ----------------------------------------------------------
    def _manifest_problems(self, manifest, items, train_subjects, answer_key) -> list[str]:
        wf = self.registry.workflow(self.config.workflow)
        return verify_manifest(
            manifest,
            benchmark_spec=self.config.benchmark_spec,
            workflow_config=wf.to_config(),
            components=self.registry.component_records(self.config.workflow),
            holdout_item_ids=[i.item_id for i in items],
            holdout_subject_ids=[i.subject_id for i in items],
            train_subject_ids=train_subjects,
            answer_key=answer_key,
            allowed_tools=self.config.allowed_tools,
        )

    def _run_item(self, item: EvalItem, adapter: MCPAdapter) -> EvalResult:
        wf = self.registry.workflow(self.config.workflow)
        state: dict[str, Any] = {"prompt": item.prompt, **dict(item.inputs)}
        provenance: list[dict[str, Any]] = []
        ctx = SkillContext(invoke=adapter.invoke_for_skill, item_id=item.item_id)
        try:
            for step in wf.steps:
                skill = self.registry.skill(step.skill)
                before = adapter.calls
                out = skill.run(ctx, state)
                if not isinstance(out, Mapping):
                    raise TypeError(f"skill {skill.name} must return a mapping")
                for inv in skill.invariants:
                    msg = inv(out)
                    if msg:
                        raise ValueError(f"skill {skill.name} invariant failed: {msg}")
                provenance.append({
                    "step": step.name or step.skill,
                    "skill": skill.name,
                    "skill_version": skill.version,
                    "tool_calls": adapter.calls - before,
                    "output_sha256": sha256_json(dict(out)),
                })
                state = {**state, **dict(out)}
        except Exception as e:
            return EvalResult(item.item_id, item.subject_id, {}, tuple(provenance), "error", f"{type(e).__name__}: {e}")
        # Only the declared answer field leaves the runner, so intermediate
        # inputs echoed through the state cannot leak into locked outputs.
        final = {"answer": state["answer"]} if "answer" in state else {}
        if "answer" not in state:
            return EvalResult(item.item_id, item.subject_id, final, tuple(provenance), "error", "workflow produced no answer")
        return EvalResult(item.item_id, item.subject_id, final, tuple(provenance))

    # -- main -------------------------------------------------------------
    def run(
        self,
        manifest: PreRegistrationManifest,
        items: Sequence[EvalItem],
        *,
        train_subjects: Iterable[str],
        answer_key: Mapping[str, Any],
        kb_docs: Iterable[str] | Mapping[str, str] = (),
        scorer: Scorer | None = None,
    ) -> RunReport:
        cfg = self.config
        run_dir = Path(cfg.run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        trace = AuditTrace(run_dir / "trace.jsonl")
        train_subjects = list(train_subjects)
        gates: dict[str, dict[str, Any]] = {}
        trace.append("run_start", prereg_id=manifest.prereg_id, manifest_sha256=manifest.manifest_sha256,
                     workflow=cfg.workflow, n_items=len(items))

        # 1. pre-run gates
        problems = self._manifest_problems(manifest, items, train_subjects, answer_key)
        gates["prereg_manifest_pre"] = {"name": "prereg_manifest", "passed": not problems, "findings": problems}
        path_problems = check_path_isolation(cfg.agent_visible_roots, cfg.sealed_paths)
        gates["path_isolation"] = {"name": "answer_key_path_isolation", "passed": not path_problems, "findings": path_problems}
        overlap = check_subject_overlap(train_subjects, [i.subject_id for i in items],
                                        dev_subjects=cfg.dev_subjects, aliases=cfg.subject_aliases)
        gates["subject_overlap"] = overlap.to_dict()
        answers = [str(v) for k, v in answer_key.items() if not str(k).endswith("::reference_text")]
        kb = check_kb_leakage(
            kb_docs,
            holdout_answers=answers,
            holdout_identifiers=[i.item_id for i in items] + [i.subject_id for i in items],
            holdout_texts=[i.prompt for i in items],
        )
        gates["kb_leakage"] = kb.to_dict()
        diff_items = [
            {"item_id": i.item_id, "prompt": i.prompt, "options": list(i.inputs.get("options", []) or [])}
            for i in items
        ]
        gates["answer_diff"] = check_answer_diff(diff_items, answer_key).to_dict()

        for gname, g in gates.items():
            trace.append("gate", phase="pre", gate=gname, passed=g["passed"], n_findings=len(g["findings"]))
        report = RunReport("running", manifest.manifest_sha256, gates, n_items=len(items))
        if not all(g["passed"] for g in gates.values()):
            trace.append("run_aborted", reason="pre_run_gate_failed")
            report.status = "aborted_pre_run"
            report.trace_head = trace.prev
            self._write_report(run_dir, report)
            return report

        # 2. execution
        adapter = MCPAdapter(self.registry, allowed_tools=cfg.allowed_tools, trace=trace,
                             sealed_paths=cfg.sealed_paths, offline=cfg.offline, read_only=True,
                             base_dir=cfg.agent_visible_roots[0] if cfg.agent_visible_roots else None)
        results = []
        for item in items:
            if item.split != "holdout":
                raise IntegrityError(f"item {item.item_id} is not in the holdout split")
            res = self._run_item(item, adapter)
            trace.append("item_done", item_id=item.item_id, status=res.status, output_sha256=sha256_json(dict(res.output)))
            results.append(res)

        # 3. lock outputs before scoring
        out_path = run_dir / "outputs.json"
        out_path.write_text(json.dumps([r.to_dict() for r in results], indent=2, sort_keys=True) + "\n", encoding="utf-8")
        report.outputs_sha256 = sha256_file(out_path)
        trace.append("outputs_locked", outputs_sha256=report.outputs_sha256, n_results=len(results))

        # 4. post-run gates
        problems = self._manifest_problems(manifest, items, train_subjects, answer_key)
        gates["prereg_manifest_post"] = {"name": "prereg_manifest", "passed": not problems, "findings": problems}
        ok, tprobs = verify_trace(trace.path)
        gates["trace_chain"] = {"name": "trace_chain", "passed": ok, "findings": tprobs}
        for gname in ("prereg_manifest_post", "trace_chain"):
            trace.append("gate", phase="post", gate=gname, passed=gates[gname]["passed"],
                         n_findings=len(gates[gname]["findings"]))
        if not (gates["prereg_manifest_post"]["passed"] and ok):
            trace.append("run_aborted", reason="post_run_gate_failed")
            report.status = "aborted_post_run"
            report.trace_head = trace.prev
            self._write_report(run_dir, report)
            return report

        # 5. isolated scoring
        if scorer is not None:
            if sha256_file(out_path) != report.outputs_sha256:
                raise IntegrityError("locked outputs changed before scoring")
            locked = [EvalResult(**{**d, "provenance": tuple(d["provenance"])})
                      for d in json.loads(out_path.read_text(encoding="utf-8"))]
            scores = dict(scorer(tuple(locked), dict(answer_key)))
            report.scores = scores
            trace.append("scored", scores_sha256=sha256_json(scores))
        trace.append("run_end", status="completed")
        report.status = "completed"
        report.trace_head = trace.prev
        self._write_report(run_dir, report)
        return report

    @staticmethod
    def _write_report(run_dir: Path, report: RunReport) -> None:
        (run_dir / "report.json").write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def exact_match_scorer(field_name: str = "answer") -> Scorer:
    """Reference scorer returning aggregate accuracy only (no per-item keys)."""

    def score(results: Sequence[EvalResult], key: Mapping[str, Any]) -> Mapping[str, Any]:
        n = len(results)
        correct = sum(
            1 for r in results
            if r.status == "ok" and str(r.output.get(field_name, "")).strip().casefold() == str(key.get(r.item_id, "")).strip().casefold()
        )
        return {"metric": "exact_match", "n": n, "correct": correct, "accuracy": (correct / n) if n else 0.0,
                "errors": sum(1 for r in results if r.status != "ok")}

    return score
