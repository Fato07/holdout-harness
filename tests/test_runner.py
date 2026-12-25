import json
from dataclasses import replace

import pytest

from helpers import benchmark_for, full_registry
from holdout_harness.contracts import EvalItem
from holdout_harness.integrity import sha256_file, verify_trace
from holdout_harness.runner import HoldoutRunner, RunConfig, exact_match_scorer, preregister


def setup_run(tmp_path, domain="genomics", **cfg_overrides):
    reg = full_registry()
    b = benchmark_for(domain)
    allowed = reg.workflow_tools(b.workflow)
    manifest = preregister(reg, prereg_id=f"toy-{domain}", workflow=b.workflow, benchmark_spec=b.spec_text,
                           items=b.items, train_subjects=b.train_subjects, answer_key=b.answer_key,
                           allowed_tools=allowed)
    visible = tmp_path / "agent_view"
    sealed = tmp_path / "sealed"
    visible.mkdir()
    sealed.mkdir()
    (sealed / "answers.json").write_text(json.dumps(b.answer_key))
    cfg = dict(run_dir=tmp_path / "run", prereg_id=manifest.prereg_id, workflow=b.workflow,
               benchmark_spec=b.spec_text, allowed_tools=allowed,
               agent_visible_roots=[visible], sealed_paths=[sealed])
    cfg.update(cfg_overrides)
    return reg, b, manifest, RunConfig(**cfg)


def test_clean_run_completes_and_scores(tmp_path):
    reg, b, manifest, cfg = setup_run(tmp_path)
    report = HoldoutRunner(reg, cfg).run(manifest, b.items, train_subjects=b.train_subjects,
                                         answer_key=b.answer_key, kb_docs=b.kb_docs, scorer=exact_match_scorer())
    assert report.status == "completed", report.gates
    assert all(g["passed"] for g in report.gates.values())
    assert set(report.gates) >= {"prereg_manifest_pre", "prereg_manifest_post", "path_isolation",
                                 "subject_overlap", "kb_leakage", "answer_diff", "trace_chain"}
    assert report.scores["accuracy"] == 1.0
    assert report.outputs_sha256 == sha256_file(cfg.run_dir / "outputs.json")
    assert verify_trace(cfg.run_dir / "trace.jsonl", expected_head=report.trace_head)[0]
    outputs = json.loads((cfg.run_dir / "outputs.json").read_text())
    assert all(set(o["output"]) == {"answer"} for o in outputs)
    assert all(o["provenance"] for o in outputs)


def test_prerun_manifest_mismatch_aborts_before_execution(tmp_path):
    reg, b, manifest, cfg = setup_run(tmp_path, benchmark_spec="edited spec after lock")
    report = HoldoutRunner(reg, cfg).run(manifest, b.items, train_subjects=b.train_subjects,
                                         answer_key=b.answer_key, scorer=exact_match_scorer())
    assert report.status == "aborted_pre_run"
    assert not report.gates["prereg_manifest_pre"]["passed"]
    assert not (cfg.run_dir / "outputs.json").exists()
    assert report.scores is None


def test_changed_answer_key_is_detected(tmp_path):
    reg, b, manifest, cfg = setup_run(tmp_path)
    tampered = dict(b.answer_key)
    tampered[b.items[0].item_id] = "something_else"
    report = HoldoutRunner(reg, cfg).run(manifest, b.items, train_subjects=b.train_subjects, answer_key=tampered)
    assert report.status == "aborted_pre_run"
    assert "sealed_split.answer_key_sha256 mismatch" in report.gates["prereg_manifest_pre"]["findings"]


def test_subject_overlap_aborts(tmp_path):
    reg, b, manifest, cfg = setup_run(tmp_path)
    leaked_train = b.train_subjects + [b.items[0].subject_id]
    manifest2 = preregister(reg, prereg_id="x", workflow=b.workflow, benchmark_spec=b.spec_text, items=b.items,
                            train_subjects=leaked_train, answer_key=b.answer_key, allowed_tools=cfg.allowed_tools)
    report = HoldoutRunner(reg, cfg).run(manifest2, b.items, train_subjects=leaked_train, answer_key=b.answer_key)
    assert report.status == "aborted_pre_run"
    assert not report.gates["subject_overlap"]["passed"]


def test_kb_leakage_aborts(tmp_path):
    reg, b, manifest, cfg = setup_run(tmp_path)
    kb = b.kb_docs + [f"cached note: item answer was {b.answer_key[b.items[0].item_id]}"]
    report = HoldoutRunner(reg, cfg).run(manifest, b.items, train_subjects=b.train_subjects,
                                         answer_key=b.answer_key, kb_docs=kb)
    assert report.status == "aborted_pre_run"
    assert not report.gates["kb_leakage"]["passed"]


def test_answer_diff_aborts(tmp_path):
    reg, b, manifest, cfg = setup_run(tmp_path)
    first = b.items[0]
    items = [replace(first, prompt=first.prompt + f" Hint: {b.answer_key[first.item_id]}")] + list(b.items[1:])
    manifest2 = preregister(reg, prereg_id="x", workflow=b.workflow, benchmark_spec=b.spec_text, items=items,
                            train_subjects=b.train_subjects, answer_key=b.answer_key, allowed_tools=cfg.allowed_tools)
    report = HoldoutRunner(reg, cfg).run(manifest2, items, train_subjects=b.train_subjects, answer_key=b.answer_key)
    assert report.status == "aborted_pre_run"
    assert not report.gates["answer_diff"]["passed"]


def test_path_isolation_aborts(tmp_path):
    reg, b, manifest, cfg = setup_run(tmp_path)
    (cfg.agent_visible_roots[0] / "oops").symlink_to(cfg.sealed_paths[0] / "answers.json")
    report = HoldoutRunner(reg, cfg).run(manifest, b.items, train_subjects=b.train_subjects, answer_key=b.answer_key)
    assert report.status == "aborted_pre_run"
    assert not report.gates["path_isolation"]["passed"]


def test_postrun_manifest_change_blocks_scoring(tmp_path):
    reg, b, manifest, cfg = setup_run(tmp_path)
    tool = reg.tools["genomics.gc_content"]

    def mutating_scorer(results, key):  # pragma: no cover - must never be called
        raise AssertionError("scorer must not run after a failed post-run gate")

    original_run_item = HoldoutRunner._run_item

    def tamper_during_run(self, item, adapter):
        object.__setattr__(tool, "version", "9.9.9")
        return original_run_item(self, item, adapter)

    HoldoutRunner._run_item = tamper_during_run
    try:
        report = HoldoutRunner(reg, cfg).run(manifest, b.items, train_subjects=b.train_subjects,
                                             answer_key=b.answer_key, scorer=mutating_scorer)
    finally:
        HoldoutRunner._run_item = original_run_item
        object.__setattr__(tool, "version", "0.1.0")
    assert report.status == "aborted_post_run"
    assert not report.gates["prereg_manifest_post"]["passed"]
    assert report.scores is None


def test_non_holdout_item_rejected(tmp_path):
    reg, b, manifest, cfg = setup_run(tmp_path)
    items = [replace(b.items[0], split="train")] + list(b.items[1:])
    with pytest.raises(Exception):
        HoldoutRunner(reg, cfg).run(manifest, items, train_subjects=b.train_subjects, answer_key=b.answer_key)
