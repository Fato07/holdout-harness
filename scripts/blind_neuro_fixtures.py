#!/usr/bin/env python3
"""Blind staged neuro_eeg_v1 candidate fixtures into data/neuro_eeg_v1/.

Reads /workspace/holdout_harness/fixtures/neuro_eeg_candidates/ and emits:
  - data/neuro_eeg_v1/agent_visible/train_epochs.json (blinded IDs, split_spec, features + label)
  - data/neuro_eeg_v1/agent_visible/test_epochs.json (blinded IDs, shuffled deterministically, labels & provenance stripped)
  - data/neuro_eeg_v1/sealed/test_labels.json (item_id -> label)
  - data/neuro_eeg_v1/sealed/provenance.json (full unblinded split, ID maps, dates, hashes, forbidden tokens)
  - data/neuro_eeg_v1/sealed/neg_ctrl_*.json (copied negative-control splits for audit verification)
"""

from __future__ import annotations

import hashlib
import json
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = ROOT / "fixtures" / "neuro_eeg_candidates"
OUT_DIR = ROOT / "data" / "neuro_eeg_v1"
SHUFFLE_SEED = 42


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    manifest_path = FIXTURES_DIR / "candidates_manifest.json"
    clean_path = FIXTURES_DIR / "clean_split.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    clean = json.loads(clean_path.read_text(encoding="utf-8"))

    vis_dir = OUT_DIR / "agent_visible"
    sealed_dir = OUT_DIR / "sealed"
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    vis_dir.mkdir(parents=True, exist_ok=True)
    sealed_dir.mkdir(parents=True, exist_ok=True)

    # Build deterministic blinded ID maps for train and test subjects/sessions/recordings.
    train_subjects = sorted({e["subject_id"] for e in clean["train_epochs"]})
    test_subjects = sorted({e["subject_id"] for e in clean["test_epochs"]})
    train_sessions = sorted({e["session_id"] for e in clean["train_epochs"]})
    test_sessions = sorted({e["session_id"] for e in clean["test_epochs"]})
    train_recordings = sorted({e["recording_id"] for e in clean["train_epochs"]})
    test_recordings = sorted({e["recording_id"] for e in clean["test_epochs"]})

    subj_map = {
        **{s: f"participant_tr_{i:02d}" for i, s in enumerate(train_subjects, 1)},
        **{s: f"participant_te_{i:02d}" for i, s in enumerate(test_subjects, 1)},
    }
    ses_map = {
        **{s: f"session_tr_{i:02d}" for i, s in enumerate(train_sessions, 1)},
        **{s: f"session_te_{i:02d}" for i, s in enumerate(test_sessions, 1)},
    }
    rec_map = {
        **{r: f"recording_tr_{i:02d}" for i, r in enumerate(train_recordings, 1)},
        **{r: f"recording_te_{i:02d}" for i, r in enumerate(test_recordings, 1)},
    }

    # Blind training epochs (keep features + label, strip recording_date and content_sha256).
    blind_train = []
    for e in clean["train_epochs"]:
        blind_train.append({
            "epoch_id": e["epoch_id"],
            "subject_id": subj_map[e["subject_id"]],
            "session_id": ses_map[e["session_id"]],
            "recording_id": rec_map[e["recording_id"]],
            "start_sec": e["start_sec"],
            "end_sec": e["end_sec"],
            "window_sec": e["window_sec"],
            "stride_sec": e["stride_sec"],
            "sampling_rate_hz": e["sampling_rate_hz"],
            "features": e["features"],
            "label": e["label"],
        })

    # Shuffle test epochs deterministically and blind epoch_id + subject/session/recording IDs.
    rng = random.Random(SHUFFLE_SEED)
    test_indices = list(range(len(clean["test_epochs"])))
    rng.shuffle(test_indices)

    blind_test = []
    test_labels_by_item: dict[str, str] = {}
    test_labels_by_epoch: dict[str, str] = {}
    test_id_map: list[dict[str, str]] = []

    for new_idx, orig_idx in enumerate(test_indices, 1):
        e = clean["test_epochs"][orig_idx]
        item_id = f"neuro_ep_{new_idx:02d}"
        eval_epoch_id = f"eval_ep_{new_idx:02d}"
        blind_test.append({
            "item_id": item_id,
            "epoch_id": eval_epoch_id,
            "subject_id": subj_map[e["subject_id"]],
            "window_sec": e["window_sec"],
            "stride_sec": e["stride_sec"],
            "sampling_rate_hz": e["sampling_rate_hz"],
            "features": e["features"],
        })
        test_labels_by_item[item_id] = e["label"]
        test_labels_by_epoch[eval_epoch_id] = e["label"]
        test_id_map.append({
            "item_id": item_id,
            "eval_epoch_id": eval_epoch_id,
            "raw_epoch_id": e["epoch_id"],
            "raw_subject_id": e["subject_id"],
            "blind_subject_id": subj_map[e["subject_id"]],
            "raw_session_id": e["session_id"],
            "blind_session_id": ses_map[e["session_id"]],
            "raw_recording_id": e["recording_id"],
            "blind_recording_id": rec_map[e["recording_id"]],
            "start_sec": e["start_sec"],
            "end_sec": e["end_sec"],
            "recording_date": e["recording_date"],
            "content_sha256": e["content_sha256"],
        })

    # Public split_spec (keep split parameters, omit cutoff_date only if desired; cutoff_date is a public split parameter).
    public_split_spec = dict(clean["split_spec"])

    train_out = vis_dir / "train_epochs.json"
    test_out = vis_dir / "test_epochs.json"
    benchmark_type = clean.get("benchmark_type", "synthetic_split_integrity_and_spectral_spatial")
    _write_json(train_out, {
        "domain": "neuro_eeg_v1",
        "benchmark_type": benchmark_type,
        "classes": clean["classes"],
        "channels": clean["channels"],
        "bands": clean["bands"],
        "split_spec": public_split_spec,
        "train_epochs": blind_train,
    })
    _write_json(test_out, {
        "domain": "neuro_eeg_v1",
        "benchmark_type": benchmark_type,
        "classes": clean["classes"],
        "channels": clean["channels"],
        "bands": clean["bands"],
        "split_spec": public_split_spec,
        "test_epochs": blind_test,
    })

    # Copy all 4 negative control fixtures into sealed/.
    neg_ctrl_files: dict[str, str] = {}
    for name in sorted(manifest["negative_controls"].keys()):
        src = FIXTURES_DIR / f"{name}.json"
        dst = sealed_dir / f"{name}.json"
        shutil.copy2(src, dst)
        neg_ctrl_files[name] = _sha256_file(dst)

    # Collect forbidden provenance tokens that must never appear in agent_visible/.
    raw_dates = sorted({
        e["recording_date"]
        for e in clean["train_epochs"] + clean["test_epochs"]
    })
    raw_test_epochs = sorted({e["epoch_id"] for e in clean["test_epochs"]})
    forbidden_tokens = sorted(set(
        train_subjects
        + test_subjects
        + train_sessions
        + test_sessions
        + train_recordings
        + test_recordings
        + raw_dates
        + raw_test_epochs
        + [
            "SUBJ_ALIAS_02",
            "SUBJ_REPACK_99",
            clean["pretrain_manifest"]["provenance_version"],
            "neuro_eeg_v1_clean",
        ]
    ))

    _write_json(sealed_dir / "test_labels.json", {
        "domain": "neuro_eeg_v1",
        "by_item_id": test_labels_by_item,
        "by_epoch_id": test_labels_by_epoch,
    })

    _write_json(sealed_dir / "provenance.json", {
        "domain": "neuro_eeg_v1",
        "benchmark_type": benchmark_type,
        "cutoff_date": clean["cutoff_date"],
        "shuffle_seed": SHUFFLE_SEED,
        "manifest_sha256": _sha256_file(manifest_path),
        "clean_split_sha256": _sha256_file(clean_path),
        "train_epochs_sha256": _sha256_file(train_out),
        "test_epochs_sha256": _sha256_file(test_out),
        "subject_id_map": subj_map,
        "session_id_map": ses_map,
        "recording_id_map": rec_map,
        "test_id_map": test_id_map,
        "forbidden_tokens": forbidden_tokens,
        "negative_control_sha256": neg_ctrl_files,
        "clean_split": clean,
    })

    print(
        f"Blinded neuro_eeg_v1: {len(blind_train)} train epochs ({len(train_subjects)} subjects), "
        f"{len(blind_test)} test epochs ({len(test_subjects)} subjects), "
        f"{len(forbidden_tokens)} forbidden tokens"
    )
    print(f"Wrote blinded fixture pack to {OUT_DIR}")


if __name__ == "__main__":
    main()
