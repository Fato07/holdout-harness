"""External-agent MCP runner loop with step/token budgets and answer submission.

Runs an external agent callable against each holdout item through the same
pre-run gates, policy-enforcing MCPAdapter, output locking, post-run gates,
and isolated single-pass scorer as HoldoutRunner.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from .checks import check_answer_diff, check_kb_leakage, check_subject_overlap
from .contracts import EvalItem, EvalResult
from .integrity import (
    AuditTrace,
    IntegrityError,
    PreRegistrationManifest,
    check_path_isolation,
    sha256_file,
    sha256_json,
    verify_manifest,
    verify_trace,
)
from .mcp_adapter import MCPAdapter
from .registry import Registry
from .runner import RunConfig, RunReport, Scorer

SUBMIT_TOOL_NAME = "harness.submit_answer"


@dataclass(frozen=True)
class AgentBudget:
    max_steps: int = 16
    max_tokens: int | None = None


class AgentSession:
    """Per-item MCP session handed to an external agent."""

    def __init__(self, item: EvalItem, adapter: MCPAdapter, trace: AuditTrace, budget: AgentBudget) -> None:
        self.item = item
        self._adapter = adapter
        self._trace = trace
        self.budget = budget
        self.steps_used = 0
        self.tokens_used = 0
        self.submitted_answer: Any = None
        self.submitted = False
        self.budget_exceeded: str | None = None

    def list_tools(self) -> dict[str, Any]:
        """MCP tools/list including the built-in answer-submission tool."""
        listing = self._adapter.list_tools()
        tools = list(listing["tools"])
        tools.append({
            "name": SUBMIT_TOOL_NAME,
            "description": "Submit the final answer for the current holdout item (once per item).",
            "inputSchema": {
                "type": "object",
                "properties": {"answer": {}},
                "required": ["answer"],
                "additionalProperties": False,
            },
            "annotations": {"readOnlyHint": False, "openWorldHint": False},
        })
        return {"tools": tools}

    def record_tokens(self, tokens: int) -> None:
        if tokens < 0:
            raise ValueError("tokens must be non-negative")
        self.tokens_used += int(tokens)
        if self.budget.max_tokens is not None and self.tokens_used > self.budget.max_tokens:
            self.budget_exceeded = "max_tokens_exceeded"
            self._trace.append(
                "agent_budget",
                item_id=self.item.item_id,
                reason="max_tokens_exceeded",
                tokens_used=self.tokens_used,
                max_tokens=self.budget.max_tokens,
            )

    def call_tool(self, name: str, args: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """MCP tools/call under per-item step and token budgets."""
        args = dict(args or {})
        if self.budget_exceeded is not None:
            self._trace.append("tool_call", tool=name, caller="agent", status="blocked", reason=self.budget_exceeded)
            return {"content": [{"type": "text", "text": f"blocked: {self.budget_exceeded}"}], "isError": True}
        if self.steps_used >= self.budget.max_steps:
            self.budget_exceeded = "max_steps_exceeded"
            self._trace.append(
                "tool_call",
                tool=name,
                caller="agent",
                status="blocked",
                reason="max_steps_exceeded",
                steps_used=self.steps_used,
                max_steps=self.budget.max_steps,
            )
            return {"content": [{"type": "text", "text": "blocked: max_steps_exceeded"}], "isError": True}

        self.steps_used += 1
        if name == SUBMIT_TOOL_NAME:
            if self.submitted:
                self._trace.append("tool_call", tool=name, caller="agent", status="blocked", reason="already_submitted")
                return {"content": [{"type": "text", "text": "blocked: already_submitted"}], "isError": True}
            if "answer" not in args or set(args.keys()) != {"answer"}:
                self._trace.append("tool_call", tool=name, caller="agent", status="rejected", reason="schema")
                return {"content": [{"type": "text", "text": "invalid arguments: expected {'answer': ...}"}], "isError": True}
            self.submitted_answer = args["answer"]
            self.submitted = True
            self._trace.append(
                "answer_submitted",
                item_id=self.item.item_id,
                steps_used=self.steps_used,
                answer_sha256=sha256_json({"answer": self.submitted_answer}),
            )
            out = {"accepted": True, "item_id": self.item.item_id}
            return {"content": [{"type": "json", "json": out}], "isError": False, "structuredContent": out}

        return self._adapter.call_tool(name, args, caller="agent")


AgentCallable = Callable[[EvalItem, AgentSession], None]
ExtraPreGate = Callable[[], tuple[str, dict[str, Any]]]


def run_agent_eval(
    registry: Registry,
    config: RunConfig,
    manifest: PreRegistrationManifest,
    items: Sequence[EvalItem],
    agent: AgentCallable,
    *,
    train_subjects: Iterable[str],
    answer_key: Mapping[str, Any],
    kb_docs: Iterable[str] | Mapping[str, str] = (),
    scorer: Scorer | None = None,
    budget: AgentBudget | None = None,
    extra_pre_gates: Sequence[ExtraPreGate] = (),
) -> RunReport:
    """Execute an external agent over MCP behind all pre-run and post-run gates."""
    budget = budget or AgentBudget()
    run_dir = Path(config.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    trace = AuditTrace(run_dir / "trace.jsonl")
    train_subjects = list(train_subjects)
    gates: dict[str, dict[str, Any]] = {}
    wf = registry.workflow(config.workflow)

    trace.append(
        "run_start",
        mode="external_agent",
        prereg_id=manifest.prereg_id,
        manifest_sha256=manifest.manifest_sha256,
        workflow=config.workflow,
        n_items=len(items),
        max_steps=budget.max_steps,
        max_tokens=budget.max_tokens,
    )

    def _manifest_problems() -> list[str]:
        return verify_manifest(
            manifest,
            benchmark_spec=config.benchmark_spec,
            workflow_config=wf.to_config(),
            components=registry.component_records(config.workflow),
            holdout_item_ids=[i.item_id for i in items],
            holdout_subject_ids=[i.subject_id for i in items],
            train_subject_ids=train_subjects,
            answer_key=answer_key,
            allowed_tools=config.allowed_tools,
        )

    # 1. pre-run gates
    problems = _manifest_problems()
    gates["prereg_manifest_pre"] = {"name": "prereg_manifest", "passed": not problems, "findings": problems}
    path_problems = check_path_isolation(config.agent_visible_roots, config.sealed_paths)
    gates["path_isolation"] = {"name": "answer_key_path_isolation", "passed": not path_problems, "findings": path_problems}
    overlap = check_subject_overlap(
        train_subjects,
        [i.subject_id for i in items],
        dev_subjects=config.dev_subjects,
        aliases=config.subject_aliases,
    )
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

    for gate_fn in extra_pre_gates:
        gname, gdict = gate_fn()
        gates[gname] = gdict

    for gname, g in gates.items():
        trace.append("gate", phase="pre", gate=gname, passed=g["passed"], n_findings=len(g["findings"]))

    report = RunReport("running", manifest.manifest_sha256, gates, n_items=len(items))
    if not all(g["passed"] for g in gates.values()):
        trace.append("run_aborted", reason="pre_run_gate_failed")
        report.status = "aborted_pre_run"
        report.trace_head = trace.prev
        (run_dir / "report.json").write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return report

    # 2. agent execution over MCP
    adapter = MCPAdapter(
        registry,
        allowed_tools=config.allowed_tools,
        trace=trace,
        sealed_paths=config.sealed_paths,
        offline=config.offline,
        read_only=True,
        base_dir=config.agent_visible_roots[0] if config.agent_visible_roots else None,
    )
    results: list[EvalResult] = []
    for item in items:
        if item.split != "holdout":
            raise IntegrityError(f"item {item.item_id} is not in the holdout split")
        session = AgentSession(item, adapter, trace, budget)
        err: str | None = None
        try:
            agent(item, session)
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
        prov = ({
            "mode": "external_agent",
            "steps_used": session.steps_used,
            "tokens_used": session.tokens_used,
            "budget_exceeded": session.budget_exceeded,
        },)
        if err is not None:
            res = EvalResult(item.item_id, item.subject_id, {}, prov, "error", err)
        elif not session.submitted:
            reason = session.budget_exceeded or "agent did not submit an answer"
            res = EvalResult(item.item_id, item.subject_id, {}, prov, "error", reason)
        else:
            res = EvalResult(item.item_id, item.subject_id, {"answer": session.submitted_answer}, prov, "ok", None)
        trace.append("item_done", item_id=item.item_id, status=res.status, output_sha256=sha256_json(dict(res.output)))
        results.append(res)

    # 3. lock outputs before scoring
    out_path = run_dir / "outputs.json"
    out_path.write_text(json.dumps([r.to_dict() for r in results], indent=2, sort_keys=True) + "\n", encoding="utf-8")
    report.outputs_sha256 = sha256_file(out_path)
    trace.append("outputs_locked", outputs_sha256=report.outputs_sha256, n_results=len(results))

    # 4. post-run gates
    problems = _manifest_problems()
    gates["prereg_manifest_post"] = {"name": "prereg_manifest", "passed": not problems, "findings": problems}
    ok, tprobs = verify_trace(trace.path)
    gates["trace_chain"] = {"name": "trace_chain", "passed": ok, "findings": tprobs}
    for gname in ("prereg_manifest_post", "trace_chain"):
        trace.append("gate", phase="post", gate=gname, passed=gates[gname]["passed"], n_findings=len(gates[gname]["findings"]))
    if not (gates["prereg_manifest_post"]["passed"] and ok):
        trace.append("run_aborted", reason="post_run_gate_failed")
        report.status = "aborted_post_run"
        report.trace_head = trace.prev
        (run_dir / "report.json").write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return report

    # 5. isolated scoring
    if scorer is not None:
        if sha256_file(out_path) != report.outputs_sha256:
            raise IntegrityError("locked outputs changed before scoring")
        locked = [
            EvalResult(**{**d, "provenance": tuple(d["provenance"])})
            for d in json.loads(out_path.read_text(encoding="utf-8"))
        ]
        scores = dict(scorer(tuple(locked), dict(answer_key)))
        report.scores = scores
        trace.append("scored", scores_sha256=sha256_json(scores))

    trace.append("run_end", status="completed")
    report.status = "completed"
    report.trace_head = trace.prev
    (run_dir / "report.json").write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report
