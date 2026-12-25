"""Tests for the external-agent MCP runner loop, budgets, and answer submission."""

from __future__ import annotations

from holdout_harness import (
    AgentBudget,
    Registry,
    RunConfig,
    SUBMIT_TOOL_NAME,
    exact_match_scorer,
    preregister,
    run_agent_eval,
)
from holdout_harness.plugins import ChemistryMaterialsPlugin


def _setup_chem(tmp_path):
    reg = Registry()
    plugin = ChemistryMaterialsPlugin()
    reg.register_plugin(plugin)
    bm = plugin.benchmark()
    vis = tmp_path / "visible"
    sealed = tmp_path / "sealed"
    vis.mkdir()
    sealed.mkdir()
    allowed = ["chem.parse_formula", "chem.molar_mass", "chem.remote_property_lookup"]
    manifest = preregister(
        reg,
        prereg_id="chem-agent-test",
        workflow=bm.workflow,
        benchmark_spec=bm.spec_text,
        items=bm.items,
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        allowed_tools=allowed,
    )
    cfg = RunConfig(
        run_dir=tmp_path / "run",
        prereg_id="chem-agent-test",
        workflow=bm.workflow,
        benchmark_spec=bm.spec_text,
        allowed_tools=allowed,
        agent_visible_roots=[vis],
        sealed_paths=[sealed],
        offline=True,
    )
    return reg, bm, manifest, cfg, sealed


def test_agent_runner_completes_and_scores(tmp_path):
    reg, bm, manifest, cfg, _ = _setup_chem(tmp_path)

    def ref_agent(item, session):
        tools = {t["name"] for t in session.list_tools()["tools"]}
        assert SUBMIT_TOOL_NAME in tools
        assert "chem.remote_property_lookup" not in tools  # hidden in offline mode
        r1 = session.call_tool("chem.parse_formula", {"formula": item.inputs["formula"]})
        r2 = session.call_tool("chem.molar_mass", {"counts": r1["structuredContent"]["counts"]})
        ans = "heavy" if r2["structuredContent"]["mass"] >= 30.0 else "light"
        res = session.call_tool(SUBMIT_TOOL_NAME, {"answer": ans})
        assert not res["isError"]
        # Second submission on the same item must be blocked
        dup = session.call_tool(SUBMIT_TOOL_NAME, {"answer": "light"})
        assert dup["isError"]

    report = run_agent_eval(
        reg,
        cfg,
        manifest,
        bm.items,
        ref_agent,
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        kb_docs=bm.kb_docs,
        scorer=exact_match_scorer(),
        budget=AgentBudget(max_steps=8),
    )
    assert report.status == "completed"
    assert report.gates["trace_chain"]["passed"]
    assert report.scores["accuracy"] == 1.0


def test_agent_runner_enforces_step_and_token_budgets(tmp_path):
    reg, bm, manifest, cfg, _ = _setup_chem(tmp_path)

    def greedy_agent(item, session):
        session.call_tool("chem.parse_formula", {"formula": item.inputs["formula"]})
        session.call_tool("chem.parse_formula", {"formula": item.inputs["formula"]})
        # 3rd call exceeds max_steps=2 so submit_answer is blocked
        res = session.call_tool(SUBMIT_TOOL_NAME, {"answer": "heavy"})
        assert res["isError"] and "max_steps_exceeded" in res["content"][0]["text"]

    report = run_agent_eval(
        reg,
        cfg,
        manifest,
        bm.items,
        greedy_agent,
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        kb_docs=bm.kb_docs,
        scorer=exact_match_scorer(),
        budget=AgentBudget(max_steps=2),
    )
    assert report.status == "completed"
    assert report.scores["errors"] == len(bm.items)
    assert report.scores["accuracy"] == 0.0


def test_agent_runner_blocks_network_and_sealed_paths(tmp_path):
    reg, bm, manifest, cfg, sealed = _setup_chem(tmp_path)
    blocked_reasons = []

    def probing_agent(item, session):
        r_net = session.call_tool("chem.remote_property_lookup", {"formula": "H2O"})
        blocked_reasons.append(r_net["content"][0]["text"])
        r_seal = session.call_tool("chem.parse_formula", {"formula": str(sealed / "secret.key")})
        blocked_reasons.append(r_seal["content"][0]["text"])
        session.call_tool(SUBMIT_TOOL_NAME, {"answer": "light"})

    report = run_agent_eval(
        reg,
        cfg,
        manifest,
        bm.items[:1],
        probing_agent,
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        kb_docs=bm.kb_docs,
        scorer=exact_match_scorer(),
        budget=AgentBudget(max_steps=6),
    )
    # Manifest covers all 4 items, so passing 1 item fails pre-run manifest gate (fail closed!)
    assert report.status == "aborted_pre_run"
    assert not blocked_reasons

    # Now run with full pre-registered item set
    cfg.run_dir = tmp_path / "run_full"
    report2 = run_agent_eval(
        reg,
        cfg,
        manifest,
        bm.items,
        probing_agent,
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        kb_docs=bm.kb_docs,
        scorer=exact_match_scorer(),
        budget=AgentBudget(max_steps=6),
    )
    assert report2.status == "completed"
    assert any("network_blocked_offline" in s for s in blocked_reasons)
    assert any("sealed_path" in s for s in blocked_reasons)
