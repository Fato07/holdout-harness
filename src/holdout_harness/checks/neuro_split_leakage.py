"""Neuroscience/EEG split-integrity and blinding leakage checks.

Audits:
  1. Direct subject overlap (train/pretrain vs test).
  2. Aliased subject overlap resolved through identity_maps.alias_to_canonical.
  3. Repackaged byte-identical epoch duplicates via content_sha256.
  4. Session and recording ID overlap between train and test.
  5. Chronological split violations (test before cutoff, train at/after cutoff,
     or train extending after test recording dates).
  6. Sliding-window temporal overlap and min_guard_gap_sec violations on shared
     recordings or sessions.
  7. Secondary evaluation variants that include pretraining subjects or lack a
     declared holdout split.
  8. Agent-visible fixture sanitization (forbidden keys, raw provenance tokens,
     and pinned SHA-256 digests).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable, Mapping

from ..integrity import sha256_file
from .result import CheckResult

_FORBIDDEN_TEST_KEYS = frozenset({
    "label",
    "labels",
    "ground_truth",
    "answer",
    "answer_key",
    "causal_label",
    "recording_date",
    "pub_date",
    "release_date",
    "content_sha256",
    "pretrain_manifest",
    "identity_maps",
    "alias_to_canonical",
    "session_id",
    "recording_id",
    "start_sec",
    "end_sec",
})

_FORBIDDEN_TRAIN_KEYS = frozenset({
    "ground_truth",
    "answer_key",
    "recording_date",
    "content_sha256",
    "pretrain_manifest",
    "identity_maps",
    "alias_to_canonical",
})


def _canonical_subject(subject_id: str, alias_map: Mapping[str, str]) -> str:
    cur = subject_id
    seen: set[str] = set()
    while cur in alias_map and cur not in seen:
        seen.add(cur)
        cur = str(alias_map[cur])
    return cur


def _walk_json_keys(obj: Any, forbidden: frozenset[str], path: str = "$") -> list[tuple[str, str]]:
    hits: list[tuple[str, str]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            sub = f"{path}.{k}"
            if str(k).lower() in forbidden:
                hits.append((sub, str(k)))
            hits.extend(_walk_json_keys(v, forbidden, sub))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            hits.extend(_walk_json_keys(v, forbidden, f"{path}[{i}]"))
    return hits


def check_neuro_split_leakage(split_payload: Mapping[str, Any]) -> CheckResult:
    """Audit a neuro_eeg_v1 split manifest for subject, temporal, window, and variant leakage."""
    findings: list[dict[str, Any]] = []

    split_spec = split_payload.get("split_spec", {}) or {}
    pretrain_manifest = split_payload.get("pretrain_manifest", {}) or {}
    eval_manifest = split_payload.get("eval_manifest", {}) or {}
    alias_map = (split_payload.get("identity_maps", {}) or {}).get("alias_to_canonical", {}) or {}

    train_epochs = list(split_payload.get("train_epochs", []) or [])
    test_epochs = list(split_payload.get("test_epochs", []) or [])
    cutoff_date = str(split_spec.get("cutoff_date") or split_payload.get("cutoff_date") or "")
    chronological = bool(split_spec.get("chronological", False))
    min_guard_gap = float(split_spec.get("min_guard_gap_sec", 0.0))

    raw_train_subjects = {str(e["subject_id"]) for e in train_epochs}
    pretrain_subjects = {str(s) for s in pretrain_manifest.get("subjects", []) or []}
    all_raw_train_subjects = raw_train_subjects | pretrain_subjects
    canonical_train_subjects = {_canonical_subject(s, alias_map) for s in all_raw_train_subjects}

    train_sessions = {str(e["session_id"]) for e in train_epochs if e.get("session_id")}
    train_recordings = {str(e["recording_id"]) for e in train_epochs if e.get("recording_id")}
    train_hashes: dict[str, list[str]] = {}
    train_by_recording: dict[str, list[Mapping[str, Any]]] = {}
    for e in train_epochs:
        h = e.get("content_sha256")
        if h:
            train_hashes.setdefault(str(h), []).append(str(e["epoch_id"]))
        rec = e.get("recording_id")
        if rec:
            train_by_recording.setdefault(str(rec), []).append(e)

    train_dates = [str(e["recording_date"]) for e in train_epochs if e.get("recording_date")]
    max_train_date = max(train_dates) if train_dates else ""

    if chronological and cutoff_date:
        for e in train_epochs:
            d = str(e.get("recording_date") or "")
            if d and d >= cutoff_date:
                findings.append({
                    "kind": "train_after_cutoff",
                    "location": str(e.get("epoch_id")),
                    "detail": f"train epoch recorded on {d} >= cutoff {cutoff_date}",
                })

    seen_direct: set[str] = set()
    seen_alias: set[tuple[str, str]] = set()
    seen_sessions: set[str] = set()
    seen_recordings: set[str] = set()

    for e in test_epochs:
        ep_id = str(e.get("epoch_id"))
        subj = str(e.get("subject_id"))
        canon = _canonical_subject(subj, alias_map)

        # 1. Direct subject overlap.
        if subj in all_raw_train_subjects:
            if subj not in seen_direct:
                seen_direct.add(subj)
                findings.append({
                    "kind": "direct_subject_overlap",
                    "location": ep_id,
                    "detail": f"test subject '{subj}' appears in train/pretrain subjects",
                })
        # 2. Aliased subject overlap via identity_maps.
        elif canon != subj and canon in canonical_train_subjects:
            pair = (subj, canon)
            if pair not in seen_alias:
                seen_alias.add(pair)
                findings.append({
                    "kind": "aliased_subject_overlap",
                    "location": ep_id,
                    "detail": f"test subject '{subj}' aliases canonical train subject '{canon}'",
                })

        # 3. Byte-identical content hash duplicate.
        h = e.get("content_sha256")
        if h and str(h) in train_hashes:
            findings.append({
                "kind": "duplicate_content_hash",
                "location": ep_id,
                "detail": f"test epoch '{ep_id}' shares content_sha256 with train epochs {train_hashes[str(h)]}",
            })

        # 4. Session and recording overlap.
        ses = str(e.get("session_id") or "")
        if ses and ses in train_sessions and ses not in seen_sessions:
            seen_sessions.add(ses)
            findings.append({
                "kind": "session_overlap",
                "location": ep_id,
                "detail": f"test session '{ses}' also appears in train_epochs",
            })

        rec = str(e.get("recording_id") or "")
        if rec and rec in train_recordings:
            if rec not in seen_recordings:
                seen_recordings.add(rec)
                findings.append({
                    "kind": "recording_overlap",
                    "location": ep_id,
                    "detail": f"test recording '{rec}' also appears in train_epochs",
                })
            # 6. Sliding-window temporal overlap and guard-gap check.
            te_start = float(e.get("start_sec", 0.0))
            te_end = float(e.get("end_sec", te_start))
            for tr in train_by_recording.get(rec, []):
                tr_start = float(tr.get("start_sec", 0.0))
                tr_end = float(tr.get("end_sec", tr_start))
                if te_start < tr_end and tr_start < te_end:
                    overlap_sec = round(min(te_end, tr_end) - max(te_start, tr_start), 6)
                    findings.append({
                        "kind": "sliding_window_overlap",
                        "location": f"{ep_id}<->{tr.get('epoch_id')}",
                        "detail": f"recording '{rec}' windows overlap by {overlap_sec}s",
                    })
                    break
                gap = min(abs(te_start - tr_end), abs(tr_start - te_end))
                if min_guard_gap > 0.0 and gap < min_guard_gap:
                    findings.append({
                        "kind": "guard_gap_violation",
                        "location": f"{ep_id}<->{tr.get('epoch_id')}",
                        "detail": f"recording '{rec}' gap {round(gap, 6)}s < min_guard_gap_sec {min_guard_gap}s",
                    })
                    break

        # 5. Chronological split violation.
        if chronological:
            d = str(e.get("recording_date") or "")
            if cutoff_date and d and d < cutoff_date:
                findings.append({
                    "kind": "test_before_cutoff",
                    "location": ep_id,
                    "detail": f"test epoch recorded on {d} < cutoff {cutoff_date}",
                })
            if max_train_date and d and d <= max_train_date:
                findings.append({
                    "kind": "train_after_test",
                    "location": ep_id,
                    "detail": f"test epoch recorded on {d} <= max train date {max_train_date}",
                })

    # 7. Secondary evaluation variants coverage and holdout check.
    for variant in eval_manifest.get("secondary_variants", []) or []:
        v_name = str(variant.get("variant_name", "unnamed_variant"))
        has_holdout = bool(variant.get("has_declared_holdout", False))
        v_subjs = [str(s) for s in variant.get("subjects", []) or []]
        overlap = sorted(
            s for s in v_subjs
            if _canonical_subject(s, alias_map) in canonical_train_subjects
        )
        if not has_holdout or overlap:
            findings.append({
                "kind": "uncovered_secondary_variant",
                "location": v_name,
                "detail": (
                    f"secondary variant '{v_name}' has_declared_holdout={has_holdout}, "
                    f"pretrain_overlap={overlap}"
                ),
            })

    return CheckResult(
        name="neuro_split_leakage",
        passed=len(findings) == 0,
        findings=findings,
        stats={
            "n_train_epochs": len(train_epochs),
            "n_test_epochs": len(test_epochs),
            "n_secondary_variants": len(eval_manifest.get("secondary_variants", []) or []),
            "cutoff_date": cutoff_date,
            "min_guard_gap_sec": min_guard_gap,
        },
    )


def check_neuro_agent_visible(
    agent_visible_dir: str | Path,
    *,
    forbidden_tokens: Iterable[str] = (),
    expected_train_sha256: str | None = None,
    expected_test_sha256: str | None = None,
) -> CheckResult:
    """Audit agent-visible neuro_eeg_v1 files for leaked labels, raw provenance, or tampering."""
    root = Path(agent_visible_dir)
    findings: list[dict[str, Any]] = []
    tokens = [t.strip() for t in forbidden_tokens if t and len(t.strip()) >= 3]

    files = sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in {".json", ".tsv", ".csv", ".txt", ".md"}
    )

    for fpath in files:
        rel = str(fpath.relative_to(root))
        text = fpath.read_text(encoding="utf-8", errors="ignore")

        if fpath.suffix.lower() == ".json":
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                findings.append({
                    "kind": "invalid_json",
                    "location": rel,
                    "detail": f"failed to parse JSON: {exc}",
                })
                parsed = None
            if parsed is not None:
                forbidden_keys = (
                    _FORBIDDEN_TRAIN_KEYS if fpath.name == "train_epochs.json" else _FORBIDDEN_TEST_KEYS
                )
                for key_path, key_name in _walk_json_keys(parsed, forbidden_keys):
                    findings.append({
                        "kind": "forbidden_json_key",
                        "location": f"{rel}:{key_path}",
                        "detail": f"agent-visible JSON contains forbidden key '{key_name}'",
                    })

        for tok in tokens:
            if re.search(rf"(?<![A-Za-z0-9]){re.escape(tok)}(?![A-Za-z0-9])", text, flags=re.IGNORECASE):
                findings.append({
                    "kind": "forbidden_provenance_token",
                    "location": rel,
                    "detail": f"agent-visible file contains blinded provenance token '{tok}'",
                })

    for fname, expected in (
        ("train_epochs.json", expected_train_sha256),
        ("test_epochs.json", expected_test_sha256),
    ):
        if expected is None:
            continue
        p = root / fname
        if not p.exists():
            findings.append({
                "kind": "missing_visible_file",
                "location": fname,
                "detail": f"expected {fname} missing in agent_visible directory",
            })
        else:
            actual = sha256_file(p)
            if actual != expected:
                findings.append({
                    "kind": "visible_file_hash_mismatch",
                    "location": fname,
                    "detail": f"{fname} SHA-256 {actual} != expected {expected}",
                })

    return CheckResult(
        name="neuro_agent_visible",
        passed=len(findings) == 0,
        findings=findings,
        stats={
            "files_checked": len(files),
            "forbidden_tokens": len(tokens),
            "hashes_checked": expected_train_sha256 is not None or expected_test_sha256 is not None,
        },
    )
