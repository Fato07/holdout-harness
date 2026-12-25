import json

from helpers import full_registry
from holdout_harness.contracts import Policy, Tool
from holdout_harness.integrity import AuditTrace, verify_trace
from holdout_harness.mcp_adapter import MCPAdapter


def make_adapter(tmp_path, **kw):
    reg = full_registry()
    reg.register_tool(Tool(
        "core.sealed_reader", "0.1.0", "Scorer-side tool.",
        {"type": "object", "properties": {}}, {"type": "object", "properties": {}},
        lambda: {}, policy=Policy(reads_sealed=True, agent_visible=False)))
    sealed = tmp_path / "sealed"
    sealed.mkdir()
    (sealed / "answers.json").write_text("{}")
    visible = tmp_path / "agent_view"
    visible.mkdir()
    allowed = kw.pop("allowed", ["genomics.gc_content", "genomics.reverse_complement", "biosecurity.toy_screen",
                                 "chem.remote_property_lookup", "chem.write_report", "core.sealed_reader"])
    trace = AuditTrace(tmp_path / "trace.jsonl")
    adapter = MCPAdapter(reg, allowed_tools=allowed, trace=trace, sealed_paths=[sealed], base_dir=visible, **kw)
    return adapter, trace, sealed, visible


def err(res):
    return res["isError"], res["content"][0]["text"]


def test_list_tools_respects_allowlist_visibility_and_offline(tmp_path):
    adapter, *_ = make_adapter(tmp_path)
    names = {t["name"] for t in adapter.list_tools()["tools"]}
    assert names == {"genomics.gc_content", "genomics.reverse_complement", "chem.write_report"}
    desc = adapter.list_tools()["tools"][0]
    assert set(desc) >= {"name", "description", "inputSchema"}


def test_allowed_call_succeeds_and_is_logged(tmp_path):
    adapter, trace, *_ = make_adapter(tmp_path)
    res = adapter.call_tool("genomics.gc_content", {"sequence": "GGCC"})
    assert not res["isError"] and res["structuredContent"]["gc"] == 1.0
    entries = [json.loads(l) for l in trace.path.read_text().splitlines()]
    assert entries[-1]["event"] == "tool_call" and entries[-1]["status"] == "ok"


def test_blocks_not_allowlisted_and_unknown(tmp_path):
    adapter, *_ = make_adapter(tmp_path)
    assert err(adapter.call_tool("chem.molar_mass", {"counts": {}})) == (True, "blocked: not_allowlisted")


def test_blocks_network_when_offline_and_writes_when_read_only(tmp_path):
    adapter, *_ = make_adapter(tmp_path)
    assert err(adapter.call_tool("chem.remote_property_lookup", {"formula": "H2O"}))[1] == "blocked: network_blocked_offline"
    assert err(adapter.call_tool("chem.write_report", {"path": "out.txt"}))[1] == "blocked: writes_blocked_read_only"
    online, *_ = make_adapter(tmp_path / "b", offline=False, read_only=False) if (tmp_path / "b").mkdir() is None else (None,)
    assert not online.call_tool("chem.remote_property_lookup", {"formula": "H2O"})["isError"]


def test_blocks_hidden_and_sealed_tools_for_agent_but_skill_may_use_hidden(tmp_path):
    adapter, *_ = make_adapter(tmp_path)
    assert err(adapter.call_tool("biosecurity.toy_screen", {"text": "x"}))[1] == "blocked: not_agent_visible"
    assert adapter.invoke_for_skill("biosecurity.toy_screen", {"text": "x"}) == {"flagged": False, "n_hits": 0}
    assert err(adapter.call_tool("core.sealed_reader", {}))[1] == "blocked: sealed_reading_tool"
    try:
        adapter.invoke_for_skill("core.sealed_reader", {})
        raise AssertionError("sealed tool must be blocked for skills too")
    except RuntimeError as e:
        assert "sealed_reading_tool" in str(e)


def test_blocks_sealed_path_arguments(tmp_path):
    adapter, _, sealed, visible = make_adapter(tmp_path)
    for arg in [str(sealed / "answers.json"), "../sealed/answers.json", "sealed/answers.json"]:
        res = adapter.call_tool("genomics.gc_content", {"sequence": arg})
        assert res["isError"] and "sealed_path" in res["content"][0]["text"], arg
    (visible / "link.txt").symlink_to(sealed / "answers.json")
    assert adapter.call_tool("genomics.gc_content", {"sequence": "link.txt"})["isError"]
    nested = adapter.call_tool("genomics.reverse_complement", {"sequence": "ACGT"})
    assert not nested["isError"]


def test_schema_violations_are_rejected_and_logged(tmp_path):
    adapter, trace, *_ = make_adapter(tmp_path)
    assert adapter.call_tool("genomics.gc_content", {"sequence": 5})["isError"]
    assert adapter.call_tool("genomics.gc_content", {"sequence": "AC", "extra": 1})["isError"]
    assert adapter.call_tool("genomics.gc_content", {})["isError"]
    statuses = [json.loads(l)["status"] for l in trace.path.read_text().splitlines()]
    assert statuses == ["rejected"] * 3


def test_every_call_is_logged_and_chain_verifies(tmp_path):
    adapter, trace, *_ = make_adapter(tmp_path)
    adapter.call_tool("genomics.gc_content", {"sequence": "GGCC"})
    adapter.call_tool("chem.molar_mass", {})
    adapter.call_tool("chem.remote_property_lookup", {"formula": "H2O"})
    entries = [json.loads(l) for l in trace.path.read_text().splitlines()]
    assert len(entries) == adapter.calls == 3
    assert adapter.blocked == 2
    assert verify_trace(trace.path)[0]
