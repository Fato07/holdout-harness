import json

import pytest

from helpers import benchmark_for, full_registry
from holdout_harness.checks import check_answer_diff, check_kb_leakage, check_subject_overlap
from holdout_harness.integrity import (
    AuditTrace,
    IntegrityError,
    PreRegistrationManifest,
    check_path_isolation,
    verify_trace,
)
from holdout_harness.runner import preregister


# --- 1. KB-leakage check -----------------------------------------------------
def test_kb_leakage_clean_corpus_passes():
    res = check_kb_leakage(["notes about toy sequences"], holdout_answers=["gc_rich|coding"],
                           holdout_identifiers=["g_item_1"], holdout_texts=["Classify toy sequence by GC content"])
    assert res.passed and res.findings == []


def test_kb_leakage_detects_answer_identifier_and_fragment():
    docs = {
        "kb1": "Earlier analysis concluded GC_RICH | coding for this toy.",
        "kb2": "See record G_ITEM_1 in the archive.",
        "kb3": "Classify toy sequence TOYSEQ_A by GC content and annotation.",
    }
    res = check_kb_leakage(docs, holdout_answers=["gc_rich|coding"], holdout_identifiers=["g_item_1"],
                           holdout_texts=["Classify toy sequence TOYSEQ_A by GC content and annotation."])
    kinds = {(f["doc"], f["kind"]) for f in res.findings}
    assert not res.passed
    assert ("kb1", "answer_string") in kinds
    assert ("kb2", "identifier") in kinds
    assert ("kb3", "verbatim_fragment") in kinds


def test_kb_leakage_findings_do_not_echo_secrets():
    res = check_kb_leakage(["the answer is secretgene"], holdout_answers=["secretgene"])
    assert not res.passed
    assert "secretgene" not in json.dumps(res.to_dict())


def test_kb_leakage_identifier_needs_token_boundary():
    res = check_kb_leakage(["prefix g_item_10 suffix"], holdout_identifiers=["g_item_1"])
    assert res.passed


# --- 2. Plain-text answer-diff check -----------------------------------------
def test_answer_diff_clean_items_pass():
    items = [
        {"item_id": "q1", "prompt": "Pick one.", "options": ["alpha", "bravo", "carol"]},
        {"item_id": "q2", "prompt": "Pick one.", "options": ["delta", "echoo", "foxtrot"]},
        {"item_id": "q3", "prompt": "Pick one.", "options": ["golfy", "hotel", "india"]},
        {"item_id": "q4", "prompt": "Pick one.", "options": ["juliet", "kilo", "lima"]},
    ]
    key = {"q1": "alpha", "q2": "echoo", "q3": "india", "q4": "kilo"}
    res = check_answer_diff(items, key)
    assert res.passed, res.findings


def test_answer_diff_detects_leaked_answer_in_prompt():
    res = check_answer_diff([{"item_id": "q1", "prompt": "The answer is Mitochondria, confirm it."}], {"q1": "mitochondria"})
    assert [f["kind"] for f in res.findings] == ["leaked_answer_in_prompt"]
    assert "mitochondria" not in json.dumps(res.to_dict()).lower()


def test_answer_diff_detects_length_formatting_and_marker_cues():
    items = [
        {"item_id": "len", "prompt": "Pick.", "options": ["short", "tiny", "a much longer and more detailed correct option"]},
        {"item_id": "fmt", "prompt": "Pick.", "options": ["alpha", "**bravo**", "carol"]},
        {"item_id": "mrk", "prompt": "Pick.", "options": ["alpha", "bravo\tSPIKED", "carol"]},
    ]
    key = {"len": 2, "fmt": 1, "mrk": 1}
    kinds = {f["kind"] for f in check_answer_diff(items, key).findings}
    assert {"length_cue", "formatting_cue", "keyword_marker"} <= kinds


def test_answer_diff_detects_positional_cue():
    items = [{"item_id": f"p{i}", "prompt": "Pick.", "options": [f"aa{i}", f"bb{i}", f"cc{i}"]} for i in range(5)]
    key = {f"p{i}": 0 for i in range(5)}
    assert any(f["kind"] == "positional_cue" for f in check_answer_diff(items, key).findings)


def test_answer_diff_detects_reference_overlap():
    ref = "the quick brown fox jumps over the lazy dog today"
    res = check_answer_diff([{"item_id": "r1", "prompt": "Context: " + ref, "reference_text": ref}], {"r1": "zzz"})
    assert any(f["kind"] == "reference_text_in_prompt" for f in res.findings)


# --- 3. Train/test subject-overlap check --------------------------------------
def test_subject_overlap_disjoint_passes():
    assert check_subject_overlap(["a", "b"], ["c", "d"], dev_subjects=["e"]).passed


def test_subject_overlap_detects_train_dev_and_alias_overlap():
    res = check_subject_overlap(["S1", "b"], ["s1 ", "x"], dev_subjects=["d1"])
    assert [f["kind"] for f in res.findings] == ["train_holdout_overlap"]
    res = check_subject_overlap(["a"], ["d1"], dev_subjects=["D1"])
    assert [f["kind"] for f in res.findings] == ["dev_holdout_overlap"]
    res = check_subject_overlap(["mol_canonical_7"], ["MOL-ALIAS-7"], aliases={"mol-alias-7": "mol_canonical_7"})
    assert not res.passed
    assert "mol" not in json.dumps(res.to_dict())


def test_subject_overlap_flags_duplicate_holdout_subjects():
    res = check_subject_overlap(["a"], ["h1", "H1"])
    assert any(f["kind"] == "duplicate_holdout_subjects" for f in res.findings)


# --- 4. Pre-registration hash manifest ---------------------------------------
def _manifest():
    reg = full_registry()
    b = benchmark_for("genomics")
    m = preregister(reg, prereg_id="toy-genomics", workflow=b.workflow, benchmark_spec=b.spec_text,
                    items=b.items, train_subjects=b.train_subjects, answer_key=b.answer_key,
                    allowed_tools=reg.workflow_tools(b.workflow))
    return reg, b, m


def test_manifest_roundtrip_and_no_embedded_secrets(tmp_path):
    _, b, m = _manifest()
    path = tmp_path / "manifest.json"
    m.write(path)
    loaded = PreRegistrationManifest.load(path)
    assert loaded.manifest_sha256 == m.manifest_sha256
    text = path.read_text()
    for item in b.items:
        assert item.subject_id not in text and item.item_id not in text
    for ans in b.answer_key.values():
        assert ans not in text


def test_manifest_detects_tampering(tmp_path):
    _, _, m = _manifest()
    path = tmp_path / "manifest.json"
    d = m.to_dict()
    d["allowed_tools"].append("chem.remote_property_lookup")
    path.write_text(json.dumps(d))
    with pytest.raises(IntegrityError):
        PreRegistrationManifest.load(path)


# --- path isolation and trace ------------------------------------------------
def test_path_isolation(tmp_path):
    visible = tmp_path / "agent_view"
    sealed = tmp_path / "sealed"
    visible.mkdir()
    sealed.mkdir()
    (sealed / "key.json").write_text("{}")
    assert check_path_isolation([visible], [sealed]) == []
    (visible / "link").symlink_to(sealed / "key.json")
    assert any("symlink" in p for p in check_path_isolation([visible], [sealed]))
    assert check_path_isolation([tmp_path], [sealed])  # sealed inside visible root
    assert check_path_isolation([sealed / "key.json"], [sealed])  # visible inside sealed


def test_trace_chain_detects_edits_and_deletions(tmp_path):
    path = tmp_path / "trace.jsonl"
    t = AuditTrace(path)
    for i in range(4):
        t.append("event", i=i)
    ok, _ = verify_trace(path, expected_head=t.prev)
    assert ok
    lines = path.read_text().splitlines()
    edited = list(lines)
    edited[1] = edited[1].replace('"i":1', '"i":9')
    path.write_text("\n".join(edited) + "\n")
    assert not verify_trace(path)[0]
    path.write_text("\n".join(lines[:1] + lines[2:]) + "\n")
    assert not verify_trace(path)[0]
    path.write_text("\n".join(lines) + "\n")
    assert not verify_trace(path, expected_head="f" * 64)[0]



def test_verify_trace_single_run_rejects_appended_runs(tmp_path):
    path = tmp_path / "trace.jsonl"
    t1 = AuditTrace(path)
    t1.append("run_start", prereg_id="run_1")
    t1.append("run_end", status="completed")

    ok, problems = verify_trace(path, expected_head=t1.prev, single_run=True)
    assert ok, problems

    # Appending a second run keeps the hash chain intact, but single_run=True
    # (the default) must reject it while single_run=False still verifies the chain.
    t2 = AuditTrace(path)
    t2.append("run_start", prereg_id="run_2")
    t2.append("run_end", status="completed")

    ok_chain, chain_problems = verify_trace(path, expected_head=t2.prev, single_run=False)
    assert ok_chain, chain_problems

    ok_single, single_problems = verify_trace(path, expected_head=t2.prev, single_run=True)
    assert not ok_single
    assert any("run_start" in msg and "found 2" in msg for msg in single_problems)

    ok_default, _ = verify_trace(path, expected_head=t2.prev)
    assert not ok_default
