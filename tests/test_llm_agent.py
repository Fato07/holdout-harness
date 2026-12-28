"""Offline deterministic unit tests for the Gemini MCP agent adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from holdout_harness import (
    AgentBudget,
    EvalItem,
    Policy,
    Registry,
    RunConfig,
    Skill,
    Tool,
    Workflow,
    WorkflowStep,
    preregister,
    run_agent_eval,
)
from holdout_harness.llm_agent import (
    GeminiConfig,
    OpenAICompatConfig,
    make_gemini_mcp_agent,
    make_mcp_agent,
    make_openai_compat_mcp_agent,
    sanitize_schema_for_gemini,
    sanitize_schema_for_openai,
)


def test_sanitize_schema_for_gemini() -> None:
    raw = {
        "type": "object",
        "properties": {
            "genes": {"type": "array", "items": {"type": "string"}},
            "count": {"type": "integer"},
        },
        "required": ["genes"],
        "additionalProperties": False,
    }
    clean = sanitize_schema_for_gemini(raw)
    assert clean["type"] == "OBJECT"
    assert "additionalProperties" not in clean
    assert clean["properties"]["genes"] == {"type": "ARRAY", "items": {"type": "STRING"}}
    assert clean["properties"]["count"] == {"type": "INTEGER"}
    assert clean["required"] == ["genes"]


def test_gemini_mcp_agent_preserves_thought_signature_and_submits(tmp_path: Path) -> None:
    reg = Registry()
    reg.register_tool(Tool(
        name="demo.lookup",
        version="0.1.0",
        description="Look up a toy value.",
        input_schema={
            "type": "object",
            "properties": {"key": {"type": "string"}},
            "required": ["key"],
            "additionalProperties": False,
        },
        output_schema={"type": "object"}, fn=lambda key: {"key": key, "value": "ALPHA", "extra": "drop_me"},
        policy=Policy(network=False),
    ))
    reg.register_skill(Skill(
        "demo.solve", "0.1.0", "Solve toy item.", ("demo.lookup",), lambda i, c: c["demo.lookup"](key=i["key"])
    ))
    reg.register_workflow(Workflow("demo.wf", "0.1.0", "Toy workflow.", (WorkflowStep("demo.solve"),)))

    items = [EvalItem(item_id="i1", subject_id="s_test_1", prompt="Lookup k1 and submit.", inputs={"key": "k1"})]
    answer_key = {"i1": "ALPHA"}
    manifest = preregister(
        reg,
        prereg_id="test-llm-agent-offline",
        workflow="demo.wf",
        benchmark_spec="offline mock llm agent test",
        items=items,
        train_subjects=["s_train_1"],
        answer_key=answer_key,
        allowed_tools=["demo.lookup"],
    )

    seen_payloads: list[dict[str, Any]] = []

    def mock_transport(model: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        seen_payloads.append(dict(payload))
        if len(seen_payloads) == 1:
            return {
                "modelVersion": "gemini-3.5-flash-lite",
                "usageMetadata": {"promptTokenCount": 40, "candidatesTokenCount": 12, "totalTokenCount": 52},
                "candidates": [{
                    "content": {
                        "role": "model",
                        "parts": [{
                            "functionCall": {"name": "demo__lookup", "args": {"key": "k1"}, "id": "call_1"},
                            "thoughtSignature": "SIG_TEST_123",
                        }],
                    }
                }],
            }
        return {
            "modelVersion": "gemini-3.5-flash-lite",
            "usageMetadata": {"promptTokenCount": 60, "candidatesTokenCount": 15, "totalTokenCount": 75},
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [{
                        "functionCall": {
                            "name": "harness__submit_answer",
                            "args": {"answer": {"prediction": "ALPHA"}},
                            "id": "call_2",
                        },
                        "thoughtSignature": "SIG_TEST_456",
                    }],
                }
            }],
        }

    def formatter(tool_name: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        if tool_name == "demo.lookup":
            return {"key": payload["key"], "value": payload["value"]}
        return payload

    agent, stats = make_gemini_mcp_agent(
        config=GeminiConfig(model="gemini-3.5-flash-lite", max_turns=4),
        system_prompt="You are a careful scientific agent.",
        submit_answer_schema={
            "type": "object",
            "properties": {"prediction": {"type": "string"}},
            "required": ["prediction"],
        },
        tool_response_formatter=formatter,
        transport=mock_transport,
    )

    cfg = RunConfig(
        run_dir=tmp_path / "run",
        prereg_id=manifest.prereg_id,
        workflow="demo.wf",
        benchmark_spec="offline mock llm agent test",
        allowed_tools=["demo.lookup"],
        offline=True,
    )
    report = run_agent_eval(
        reg,
        cfg,
        manifest,
        items,
        agent,
        train_subjects=["s_train_1"],
        answer_key=answer_key,
        scorer=lambda res, key: {"acc": sum(1 for r in res if r.output["answer"]["prediction"] == key[r.item_id]) / len(res)},
        budget=AgentBudget(max_steps=6, max_tokens=500),
    )

    assert report.status == "completed"
    assert report.scores["acc"] == 1.0
    assert stats.api_calls == 2
    assert stats.tool_calls_total == 2
    assert stats.tool_calls_by_name == {"demo.lookup": 1, "harness.submit_answer": 1}
    assert stats.total_tokens == 127
    assert stats.model_versions_seen == ["gemini-3.5-flash-lite"]
    # Verify thoughtSignature and formatted response were sent on turn 2.
    turn2_contents = seen_payloads[1]["contents"]
    assert turn2_contents[1]["parts"][0]["thoughtSignature"] == "SIG_TEST_123"
    fr = turn2_contents[2]["parts"][0]["functionResponse"]
    assert fr["id"] == "call_1"
    assert fr["response"]["result"] == {"key": "k1", "value": "ALPHA"}


def test_fresh_run_dir_prevents_multi_run_trace_append(tmp_path):
    import importlib.util
    from pathlib import Path
    from holdout_harness.integrity import AuditTrace, verify_trace

    script = Path(__file__).resolve().parents[1] / "examples" / "run_v2_llm_eval.py"
    spec = importlib.util.spec_from_file_location("run_v2_llm_eval", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    run_dir = tmp_path / "clean"
    t1 = AuditTrace(mod._fresh_run_dir(run_dir) / "trace.jsonl")
    t1.append("run_start", prereg_id="r1")
    t1.append("run_end", status="completed")

    # Re-running into the same logical path via _fresh_run_dir must yield 1 run_start
    t2 = AuditTrace(mod._fresh_run_dir(run_dir) / "trace.jsonl")
    t2.append("run_start", prereg_id="r2")
    t2.append("run_end", status="completed")

    ok, problems = verify_trace(run_dir / "trace.jsonl", expected_head=t2.prev)
    assert ok, problems
    lines = [l for l in (run_dir / "trace.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert sum(1 for l in lines if "\"event\":\"run_start\"" in l) == 1


def test_sanitize_schema_for_openai() -> None:
    raw = {
        "type": "object",
        "properties": {
            "genes": {"type": "array", "items": {"type": "string"}},
            "count": {"type": "integer"},
        },
        "required": ["genes"],
        "additionalProperties": False,
    }
    clean = sanitize_schema_for_openai(raw)
    assert clean["type"] == "object"
    assert clean["additionalProperties"] is False
    assert clean["properties"]["genes"] == {"type": "array", "items": {"type": "string"}}
    assert clean["properties"]["count"] == {"type": "integer"}
    assert clean["required"] == ["genes"]


def test_openai_compat_mcp_agent_tool_loop_and_bad_json_recovery(tmp_path: Path) -> None:
    import json

    reg = Registry()
    reg.register_tool(Tool(
        name="demo.lookup",
        version="0.1.0",
        description="Look up a toy value.",
        input_schema={
            "type": "object",
            "properties": {"key": {"type": "string"}},
            "required": ["key"],
            "additionalProperties": False,
        },
        output_schema={"type": "object"},
        fn=lambda key: {"key": key, "value": "BETA", "extra": "drop_me"},
        policy=Policy(network=False),
    ))
    reg.register_skill(Skill(
        "demo.solve", "0.1.0", "Solve toy item.", ("demo.lookup",), lambda i, c: c["demo.lookup"](key=i["key"])
    ))
    reg.register_workflow(Workflow("demo.wf", "0.1.0", "Toy workflow.", (WorkflowStep("demo.solve"),)))

    items = [EvalItem(item_id="i1", subject_id="s_test_1", prompt="Lookup k1 and submit.", inputs={"key": "k1"})]
    answer_key = {"i1": "BETA"}
    manifest = preregister(
        reg,
        prereg_id="test-openai-compat-offline",
        workflow="demo.wf",
        benchmark_spec="offline mock openai-compat agent test",
        items=items,
        train_subjects=["s_train_1"],
        answer_key=answer_key,
        allowed_tools=["demo.lookup"],
    )

    seen_payloads: list[dict[str, Any]] = []

    def mock_transport(model: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        seen_payloads.append(dict(payload))
        turn = len(seen_payloads)
        if turn == 1:
            return {
                "model": "Qwen/Qwen4-35B-A3B",
                "usage": {"prompt_tokens": 30, "completion_tokens": 10, "total_tokens": 40},
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{
                            "id": "tc_bad",
                            "type": "function",
                            "function": {"name": "demo__lookup", "arguments": "{not-json"},
                        }],
                    }
                }],
            }
        if turn == 2:
            return {
                "model": "Qwen/Qwen4-35B-A3B",
                "usage": {"prompt_tokens": 50, "completion_tokens": 12, "total_tokens": 62},
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "reasoning_content": "Retry with valid JSON.",
                        "tool_calls": [{
                            "id": "tc_1",
                            "type": "function",
                            "function": {"name": "demo__lookup", "arguments": json.dumps({"key": "k1"})},
                        }],
                    }
                }],
            }
        return {
            "model": "Qwen/Qwen4-35B-A3B",
            "usage": {"prompt_tokens": 70, "completion_tokens": 18, "total_tokens": 88},
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": "tc_2",
                        "type": "function",
                        "function": {
                            "name": "harness__submit_answer",
                            "arguments": json.dumps({"answer": {"prediction": "BETA"}}),
                        },
                    }],
                }
            }],
        }

    def formatter(tool_name: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        if tool_name == "demo.lookup":
            return {"key": payload["key"], "value": payload["value"]}
        return payload

    agent, stats = make_mcp_agent(
        config=OpenAICompatConfig(model="Qwen/Qwen4-35B-A3B", max_turns=5),
        system_prompt="You are a careful scientific agent.",
        submit_answer_schema={
            "type": "object",
            "properties": {"prediction": {"type": "string"}},
            "required": ["prediction"],
        },
        tool_response_formatter=formatter,
        transport=mock_transport,
    )

    cfg = RunConfig(
        run_dir=tmp_path / "run_oai",
        prereg_id=manifest.prereg_id,
        workflow="demo.wf",
        benchmark_spec="offline mock openai-compat agent test",
        allowed_tools=["demo.lookup"],
        offline=True,
    )
    report = run_agent_eval(
        reg,
        cfg,
        manifest,
        items,
        agent,
        train_subjects=["s_train_1"],
        answer_key=answer_key,
        scorer=lambda res, key: {"acc": sum(1 for r in res if r.output["answer"]["prediction"] == key[r.item_id]) / len(res)},
        budget=AgentBudget(max_steps=6, max_tokens=500),
    )

    assert report.status == "completed"
    assert report.scores["acc"] == 1.0
    assert stats.api_calls == 3
    assert stats.tool_calls_total == 2
    assert stats.tool_calls_by_name == {"demo.lookup": 1, "harness.submit_answer": 1}
    assert stats.total_tokens == 190
    assert stats.model_versions_seen == ["Qwen/Qwen4-35B-A3B"]
    # Turn 3 messages should include tool error for tc_bad, reasoning_content, and formatted result for tc_1.
    turn3_msgs = seen_payloads[2]["messages"]
    tool_msgs = [m for m in turn3_msgs if m["role"] == "tool"]
    assert tool_msgs[0]["tool_call_id"] == "tc_bad"
    assert "error" in json.loads(tool_msgs[0]["content"])
    assert tool_msgs[1]["tool_call_id"] == "tc_1"
    assert json.loads(tool_msgs[1]["content"]) == {"key": "k1", "value": "BETA"}
