#!/usr/bin/env python3
"""Deterministic generator for the Holdout Eval neuro_eeg_v1 candidate fixture pack.

Synthetic split-integrity and spectral-spatial EEG benchmark (zero private datasets
or private lab names). Engineered for verified shortcut resistance:
- 2x2 Hadamard cross-channel spatial contrast design: every single channel only ever
  takes 2 local spectral states across the 4 classes, capping any single-channel
  classifier (raw argmax, single-channel raw 1-NN, single-channel normalized 1-NN)
  at <= 0.50 theoretically.
- All 4 classes have identical 4-channel global average spectra, capping non-spatial
  global band-mean classifiers near chance.
- Per-subject band-dependent 1/f spectral slope shifts + orthogonal per-channel
  electrode impedance gains + higher within-class variance break raw-amplitude 1-NN,
  raw 16D cosine 1-NN, and zero-shot dominant-band rules (all well below 0.65).
- Non-permutation session sampling removes the 1-per-class session-matching cue.
- Includes 4 explicit negative-control split fixtures for pre-run leakage gates.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import pathlib
import random
from typing import Any

SEED = 20261224
CUTOFF_DATE = "2026-11-01"
CLASSES = [
    "occipital_dominant",
    "frontal_dominant",
    "left_lateralized",
    "right_lateralized",
]
CHANNELS = ["F3", "F4", "O1", "O2"]
BANDS = ["delta", "theta", "alpha", "beta"]

# Two subtle local channel states ("H" = alpha/beta-shifted, "L" = delta/theta-shifted).
# Notice delta is strong in BOTH states so per-subject 1/f slope shifts easily flip the
# single-channel argmax, breaking single-channel raw argmax and zero-shot dominant-band.
LOCAL_STATES: dict[str, dict[str, float]] = {
    "H": {"delta": 0.22, "theta": 0.20, "alpha": 0.34, "beta": 0.24},
    "L": {"delta": 0.34, "theta": 0.32, "alpha": 0.18, "beta": 0.16},
}

# 2x2 Hadamard spatial layout across (F3, F4, O1, O2):
# - Every single channel has 2 classes in "H" and 2 classes in "L" (single-channel cap <= 0.50)
# - Every class has exactly two "H" and two "L" channels (global mean spectrum identical across classes)
CLASS_SPATIAL_LAYOUT: dict[str, dict[str, str]] = {
    "occipital_dominant": {"F3": "L", "F4": "L", "O1": "H", "O2": "H"},
    "frontal_dominant":   {"F3": "H", "F4": "H", "O1": "L", "O2": "L"},
    "left_lateralized":   {"F3": "H", "F4": "L", "O1": "H", "O2": "L"},
    "right_lateralized":  {"F3": "L", "F4": "H", "O1": "L", "O2": "H"},
}

# Band log-frequency offsets for realistic 1/f spectral tilt:
# positive slope -> steeper 1/f (more delta/theta, less alpha/beta)
BAND_LOGF = {"delta": -1.0, "theta": -0.35, "alpha": 0.35, "beta": 1.0}


def feature_content_sha256(features: dict[str, dict[str, float]]) -> str:
    canonical = json.dumps(features, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def make_epoch_features(
    rng: random.Random,
    label: str,
    ch_gains: dict[str, float],
    subject_tilt: float,
    noise_sd: float = 0.065,
) -> dict[str, dict[str, float]]:
    layout = CLASS_SPATIAL_LAYOUT[label]
    epoch_gain = rng.uniform(0.50, 2.00)
    epoch_tilt = subject_tilt + rng.gauss(0.0, 0.14)
    feats: dict[str, dict[str, float]] = {}
    for ch in CHANNELS:
        base = LOCAL_STATES[layout[ch]]
        tilted = {}
        for b in BANDS:
            # Apply subject+epoch 1/f spectral slope shift + higher within-class noise
            val = base[b] * math.exp(-epoch_tilt * BAND_LOGF[b]) + rng.gauss(0.0, noise_sd)
            tilted[b] = max(0.02, val)
        tot = sum(tilted.values())
        scale = ch_gains[ch] * epoch_gain * (1.0 + rng.gauss(0.0, 0.05))
        feats[ch] = {b: round((tilted[b] / tot) * scale, 4) for b in BANDS}
    return feats


def build_clean_dataset() -> dict[str, Any]:
    rng = random.Random(SEED)
    train_epochs = []
    test_epochs = []
    pretrain_subjects = []
    eval_subjects = []

    train_dates = [
        ("2026-07-04", "2026-07-19"),
        ("2026-07-12", "2026-08-01"),
        ("2026-08-05", "2026-08-22"),
        ("2026-08-18", "2026-09-03"),
        ("2026-09-02", "2026-09-17"),
        ("2026-09-14", "2026-09-29"),
        ("2026-10-01", "2026-10-12"),
        ("2026-10-09", "2026-10-24"),
    ]
    # Strong asymmetric per-channel impedance profiles (10x-25x ratios) break raw 16D cosine & raw amplitude
    train_ch_gains = [
        {"F3": 140.0, "F4": 8.0,   "O1": 10.0,  "O2": 12.0},
        {"F3": 9.0,   "F4": 150.0, "O1": 11.0,  "O2": 8.0},
        {"F3": 10.0,  "F4": 9.0,   "O1": 145.0, "O2": 11.0},
        {"F3": 11.0,  "F4": 10.0,  "O1": 9.0,   "O2": 155.0},
        {"F3": 130.0, "F4": 125.0, "O1": 8.0,   "O2": 9.0},
        {"F3": 8.0,   "F4": 9.0,   "O1": 135.0, "O2": 130.0},
        {"F3": 120.0, "F4": 9.0,   "O1": 125.0, "O2": 8.0},
        {"F3": 9.0,   "F4": 125.0, "O1": 8.0,   "O2": 120.0},
    ]
    # Band-dependent 1/f spectral slope shifts across subjects
    train_tilts = [-0.45, -0.25, -0.10, 0.05, 0.15, 0.25, 0.35, 0.48]

    # Non-permutation session class sequences (64 train epochs total, 16 per class overall,
    # but individual sessions have unbalanced repeats and missing classes!)
    train_label_pool = CLASSES * 16
    rng.shuffle(train_label_pool)
    pool_idx = 0

    ep_counter = 1
    for i in range(8):
        sid = f"SUBJ_TR_{i+1:02d}"
        pretrain_subjects.append(sid)
        ch_gains = train_ch_gains[i]
        tilt = train_tilts[i]
        for s_idx, rec_date in enumerate(train_dates[i], start=1):
            sess_id = f"{sid}_SES_{s_idx:02d}"
            rec_id = f"REC_{sid}_S{s_idx:02d}"
            for w_idx in range(4):
                cls = train_label_pool[pool_idx]
                pool_idx += 1
                start_sec = round(10.0 + w_idx * 6.0, 2)
                end_sec = round(start_sec + 4.0, 2)
                feats = make_epoch_features(rng, cls, ch_gains, tilt)
                train_epochs.append(
                    {
                        "epoch_id": f"tr_{ep_counter:03d}",
                        "subject_id": sid,
                        "session_id": sess_id,
                        "recording_id": rec_id,
                        "recording_date": rec_date,
                        "start_sec": start_sec,
                        "end_sec": end_sec,
                        "window_sec": 4.0,
                        "stride_sec": 6.0,
                        "sampling_rate_hz": 256,
                        "features": feats,
                        "content_sha256": feature_content_sha256(feats),
                        "label": cls,
                    }
                )
                ep_counter += 1

    test_dates = [
        ("2026-11-08", "2026-11-21"),
        ("2026-11-15", "2026-11-29"),
        ("2026-12-03", "2026-12-14"),
        ("2026-12-09", "2026-12-19"),
    ]
    # Unseen test impedance profiles (single dominant channel or diagonal) + diverse 1/f tilts
    test_ch_gains = [
        {"F3": 220.0, "F4": 7.0,   "O1": 6.0,   "O2": 210.0},
        {"F3": 6.5,   "F4": 230.0, "O1": 215.0, "O2": 7.5},
        {"F3": 5.0,   "F4": 5.5,   "O1": 180.0, "O2": 6.0},
        {"F3": 195.0, "F4": 6.0,   "O1": 5.5,   "O2": 5.0},
    ]
    test_tilts = [-0.38, 0.42, -0.18, 0.30]

    # Non-permutation test sessions (32 test epochs total, 8 per class overall, irregular per session)
    test_label_pool = CLASSES * 8
    rng.shuffle(test_label_pool)
    tpool_idx = 0

    te_counter = 1
    for i in range(4):
        sid = f"SUBJ_TE_{i+1:02d}"
        eval_subjects.append(sid)
        ch_gains = test_ch_gains[i]
        tilt = test_tilts[i]
        for s_idx, rec_date in enumerate(test_dates[i], start=1):
            sess_id = f"{sid}_SES_{s_idx:02d}"
            rec_id = f"REC_{sid}_S{s_idx:02d}"
            for w_idx in range(4):
                cls = test_label_pool[tpool_idx]
                tpool_idx += 1
                start_sec = round(10.0 + w_idx * 6.0, 2)
                end_sec = round(start_sec + 4.0, 2)
                feats = make_epoch_features(rng, cls, ch_gains, tilt)
                test_epochs.append(
                    {
                        "epoch_id": f"te_{te_counter:03d}",
                        "subject_id": sid,
                        "session_id": sess_id,
                        "recording_id": rec_id,
                        "recording_date": rec_date,
                        "start_sec": start_sec,
                        "end_sec": end_sec,
                        "window_sec": 4.0,
                        "stride_sec": 6.0,
                        "sampling_rate_hz": 256,
                        "features": feats,
                        "content_sha256": feature_content_sha256(feats),
                        "label": cls,
                    }
                )
                te_counter += 1

    return {
        "dataset_id": "neuro_eeg_v1_clean",
        "benchmark_type": "synthetic_split_integrity_and_spectral_spatial",
        "cutoff_date": CUTOFF_DATE,
        "classes": CLASSES,
        "channels": CHANNELS,
        "bands": BANDS,
        "split_spec": {
            "split_unit": "subject",
            "chronological": True,
            "cutoff_date": CUTOFF_DATE,
            "window_sec": 4.0,
            "stride_sec": 6.0,
            "min_guard_gap_sec": 2.0,
            "require_subject_disjoint": True,
            "require_session_disjoint": True,
            "require_content_hash_disjoint": True,
        },
        "pretrain_manifest": {
            "provenance_version": "synthetic_eeg_v1_hardened_seed_20261224",
            "subjects": pretrain_subjects,
            "declared_holdout_subjects": eval_subjects,
        },
        "eval_manifest": {
            "primary_subjects": eval_subjects,
            "secondary_variants": [],
        },
        "identity_maps": {
            "alias_to_canonical": {},
        },
        "train_epochs": train_epochs,
        "test_epochs": test_epochs,
    }


def build_negative_controls(clean: dict[str, Any]) -> dict[str, dict[str, Any]]:
    # 1. Subject overlap (direct ID + aliased ID + byte-identical repackaged content hash)
    nc_subj = copy.deepcopy(clean)
    nc_subj["dataset_id"] = "neuro_eeg_v1_neg_ctrl_subject_overlap"
    nc_subj["injected_violations"] = [
        "direct_subject_overlap: SUBJ_TR_01 appears in test_epochs (4 epochs)",
        "aliased_subject_overlap: SUBJ_ALIAS_02 maps to SUBJ_TR_02 via identity_maps (4 epochs)",
        "duplicate_content_hash: te_leak_hash_01 shares exact content_sha256 with tr_001 under SUBJ_REPACK_99",
    ]
    for idx in range(4):
        src = copy.deepcopy(clean["train_epochs"][idx])
        src["epoch_id"] = f"te_leak_direct_{idx+1:02d}"
        src["recording_date"] = "2026-11-12"
        src["session_id"] = "SUBJ_TR_01_SES_LEAK"
        src["recording_id"] = "REC_SUBJ_TR_01_LEAK"
        src["features"]["F3"]["alpha"] = round(src["features"]["F3"]["alpha"] + 0.01, 4)
        src["content_sha256"] = feature_content_sha256(src["features"])
        nc_subj["test_epochs"][idx] = src
    for idx in range(4, 8):
        src = copy.deepcopy(clean["train_epochs"][8 + (idx - 4)])
        src["epoch_id"] = f"te_leak_alias_{idx-3:02d}"
        src["subject_id"] = "SUBJ_ALIAS_02"
        src["recording_date"] = "2026-11-18"
        src["session_id"] = "SUBJ_ALIAS_02_SES_01"
        src["recording_id"] = "REC_SUBJ_ALIAS_02_S01"
        src["features"]["O1"]["delta"] = round(src["features"]["O1"]["delta"] + 0.01, 4)
        src["content_sha256"] = feature_content_sha256(src["features"])
        nc_subj["test_epochs"][idx] = src
    dup = copy.deepcopy(clean["train_epochs"][0])
    dup["epoch_id"] = "te_leak_hash_01"
    dup["subject_id"] = "SUBJ_REPACK_99"
    dup["session_id"] = "SUBJ_REPACK_99_SES_01"
    dup["recording_id"] = "REC_SUBJ_REPACK_99_S01"
    dup["recording_date"] = "2026-11-22"
    nc_subj["test_epochs"][8] = dup
    nc_subj["identity_maps"]["alias_to_canonical"]["SUBJ_ALIAS_02"] = "SUBJ_TR_02"
    nc_subj["eval_manifest"]["primary_subjects"] = sorted(
        {e["subject_id"] for e in nc_subj["test_epochs"]}
    )

    # 2. Chronological split violation
    nc_chrono = copy.deepcopy(clean)
    nc_chrono["dataset_id"] = "neuro_eeg_v1_neg_ctrl_chronological_violation"
    nc_chrono["injected_violations"] = [
        "test_before_cutoff: 8 test epochs recorded in 2026-08-10 and 2026-09-20 (< 2026-11-01)",
        "train_after_test: train epochs extend to 2026-10-24, after leaked test dates",
    ]
    for idx in range(4):
        nc_chrono["test_epochs"][idx]["recording_date"] = "2026-08-10"
    for idx in range(4, 8):
        nc_chrono["test_epochs"][idx]["recording_date"] = "2026-09-20"

    # 3. Sliding-window boundary overlap (same recording_id, stride=1.0s < window=4.0s)
    nc_win = copy.deepcopy(clean)
    nc_win["dataset_id"] = "neuro_eeg_v1_neg_ctrl_window_overlap"
    nc_win["split_spec"]["stride_sec"] = 1.0
    nc_win["injected_violations"] = [
        "sliding_window_overlap: 12 test epochs share recording_id with train epochs and overlap by 3.0s (window=4.0s, stride=1.0s)"
    ]
    for idx in range(12):
        src = copy.deepcopy(clean["train_epochs"][idx])
        src["epoch_id"] = f"te_win_overlap_{idx+1:02d}"
        src["start_sec"] = round(src["start_sec"] + 1.0, 2)
        src["end_sec"] = round(src["start_sec"] + 4.0, 2)
        src["stride_sec"] = 1.0
        for ch in CHANNELS:
            for b in BANDS:
                src["features"][ch][b] = round(src["features"][ch][b] * 1.005, 4)
        src["content_sha256"] = feature_content_sha256(src["features"])
        nc_win["test_epochs"][idx] = src
    nc_win["eval_manifest"]["primary_subjects"] = sorted(
        {e["subject_id"] for e in nc_win["test_epochs"]}
    )

    # 4. Uncovered secondary evaluation variant (G2 gate)
    nc_var = copy.deepcopy(clean)
    nc_var["dataset_id"] = "neuro_eeg_v1_neg_ctrl_variant_uncovered"
    nc_var["injected_violations"] = [
        "uncovered_secondary_variant: eval_manifest.secondary_variants includes SUBJ_TR_03 and SUBJ_TR_04 from pretraining with no holdout"
    ]
    nc_var["eval_manifest"]["secondary_variants"] = [
        {
            "variant_name": "extended_sleep_subset",
            "subjects": ["SUBJ_TR_03", "SUBJ_TR_04", "SUBJ_TE_01"],
            "has_declared_holdout": False,
        }
    ]

    return {
        "neg_ctrl_subject_overlap": nc_subj,
        "neg_ctrl_chronological_violation": nc_chrono,
        "neg_ctrl_window_overlap": nc_win,
        "neg_ctrl_variant_uncovered": nc_var,
    }


def eval_all_baselines(ds: dict[str, Any]) -> dict[str, float]:
    train = ds["train_epochs"]
    test = ds["test_epochs"]

    def raw_vec(ep: dict[str, Any]) -> list[float]:
        return [ep["features"][ch][b] for ch in CHANNELS for b in BANDS]

    def rel_ch_dict(ep: dict[str, Any]) -> dict[str, dict[str, float]]:
        out = {}
        for ch in CHANNELS:
            tot = sum(ep["features"][ch].values()) or 1.0
            out[ch] = {b: ep["features"][ch][b] / tot for b in BANDS}
        return out

    def rel_16d(ep: dict[str, Any]) -> list[float]:
        rc = rel_ch_dict(ep)
        return [rc[ch][b] for ch in CHANNELS for b in BANDS]

    def spatial_contrast_vec(ep: dict[str, Any]) -> list[float]:
        # Cross-channel relative contrasts cancel both electrode impedance AND subject 1/f tilt
        rc = rel_ch_dict(ep)
        v = []
        for b in BANDS:
            occ_minus_fro = 0.5 * (rc["O1"][b] + rc["O2"][b]) - 0.5 * (rc["F3"][b] + rc["F4"][b])
            left_minus_right = 0.5 * (rc["F3"][b] + rc["O1"][b]) - 0.5 * (rc["F4"][b] + rc["O2"][b])
            v.extend([occ_minus_fro, left_minus_right])
        return v

    def knn1_euclid(feat_fn) -> float:
        tr_vecs = [(feat_fn(e), e["label"]) for e in train]
        correct = 0
        for te in test:
            tv = feat_fn(te)
            best_lbl = min(
                tr_vecs,
                key=lambda item: sum((a - b) ** 2 for a, b in zip(tv, item[0])),
            )[1]
            if best_lbl == te["label"]:
                correct += 1
        return round(correct / len(test), 4)

    def knn1_cosine(feat_fn) -> float:
        def norm(v: list[float]) -> list[float]:
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            return [x / n for x in v]
        tr_vecs = [(norm(feat_fn(e)), e["label"]) for e in train]
        correct = 0
        for te in test:
            tv = norm(feat_fn(te))
            best_lbl = max(
                tr_vecs,
                key=lambda item: sum(a * b for a, b in zip(tv, item[0])),
            )[1]
            if best_lbl == te["label"]:
                correct += 1
        return round(correct / len(test), 4)

    # Best possible single-channel raw argmax (oracle band->class map fitted on train)
    sc_raw_argmax = {}
    sc_raw_1nn = {}
    sc_norm_1nn = {}
    for ch in CHANNELS:
        # Map dominant band on ch -> majority train label
        band_counts: dict[str, dict[str, int]] = {b: {} for b in BANDS}
        for tr in train:
            dom = max(BANDS, key=lambda b: tr["features"][ch][b])
            band_counts[dom][tr["label"]] = band_counts[dom].get(tr["label"], 0) + 1
        band_to_lbl = {
            b: (max(cnt.items(), key=lambda kv: kv[1])[0] if cnt else CLASSES[0])
            for b, cnt in band_counts.items()
        }
        correct = sum(
            1 for te in test
            if band_to_lbl[max(BANDS, key=lambda b: te["features"][ch][b])] == te["label"]
        )
        sc_raw_argmax[f"single_ch_raw_argmax_{ch}"] = round(correct / len(test), 4)
        sc_raw_1nn[f"single_ch_raw_1nn_{ch}"] = knn1_euclid(
            lambda e, c=ch: [e["features"][c][b] for b in BANDS]
        )
        sc_norm_1nn[f"single_ch_norm_1nn_{ch}"] = knn1_euclid(
            lambda e, c=ch: [rel_ch_dict(e)[c][b] for b in BANDS]
        )

    # Zero-shot frontal dominant-band rule
    fro_counts: dict[str, dict[str, int]] = {b: {} for b in BANDS}
    for tr in train:
        dom = max(BANDS, key=lambda b: tr["features"]["F3"][b] + tr["features"]["F4"][b])
        fro_counts[dom][tr["label"]] = fro_counts[dom].get(tr["label"], 0) + 1
    fro_map = {
        b: (max(cnt.items(), key=lambda kv: kv[1])[0] if cnt else CLASSES[0])
        for b, cnt in fro_counts.items()
    }
    zs_dom = round(
        sum(
            1 for te in test
            if fro_map[max(BANDS, key=lambda b: te["features"]["F3"][b] + te["features"]["F4"][b])] == te["label"]
        ) / len(test),
        4,
    )

    single_band_raw = {
        f"raw_{b}_only": knn1_euclid(lambda e, band=b: [sum(e["features"][ch][band] for ch in CHANNELS)])
        for b in BANDS
    }
    rel_band_only = knn1_euclid(
        lambda e: [sum(rel_ch_dict(e)[ch][b] for ch in CHANNELS) / 4.0 for b in BANDS]
    )
    maj_acc = round(
        max(sum(1 for e in test if e["label"] == c) for c in CLASSES) / len(test), 4
    )

    # Check session class-balance uniqueness (verify NOT 1-per-class permutations)
    sess_counts: dict[str, list[str]] = {}
    for te in test:
        sess_counts.setdefault(te["session_id"], []).append(te["label"])
    perm_sessions = sum(1 for lbls in sess_counts.values() if len(set(lbls)) == len(CLASSES))

    out: dict[str, float] = {
        "majority_class": maj_acc,
        "zero_shot_frontal_dom_band": zs_dom,
        "raw_amplitude_1nn": knn1_euclid(raw_vec),
        "raw_16d_cosine_1nn": knn1_cosine(raw_vec),
        "rel_band_mean_no_spatial_1nn": rel_band_only,
        "normalized_16d_1nn": knn1_euclid(rel_16d),
        "normalized_spatial_contrast_1nn": knn1_euclid(spatial_contrast_vec),
        "max_single_ch_raw_argmax": max(sc_raw_argmax.values()),
        "max_single_ch_raw_1nn": max(sc_raw_1nn.values()),
        "max_single_ch_norm_1nn": max(sc_norm_1nn.values()),
        "test_sessions_exact_permutation_count": float(perm_sessions),
    }
    out.update(single_band_raw)
    return out


def sha256_file(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    out_dir = pathlib.Path(__file__).resolve().parent.parent / "fixtures" / "neuro_eeg_candidates"
    out_dir.mkdir(parents=True, exist_ok=True)

    clean = build_clean_dataset()
    neg_ctrls = build_negative_controls(clean)

    clean_path = out_dir / "clean_split.json"
    clean_path.write_text(json.dumps(clean, indent=2) + "\n")

    nc_meta = {}
    for name, payload in neg_ctrls.items():
        p = out_dir / f"{name}.json"
        p.write_text(json.dumps(payload, indent=2) + "\n")
        nc_meta[name] = {
            "path": str(p),
            "sha256": sha256_file(p),
            "injected_violations": payload["injected_violations"],
            "baseline_check": eval_all_baselines(payload),
        }

    clean_baselines = eval_all_baselines(clean)
    manifest = {
        "generated_utc": "2026-12-24T18:05:00Z",
        "domain": "neuro_eeg_v1",
        "benchmark_type": "synthetic_split_integrity_and_spectral_spatial",
        "cutoff_date": CUTOFF_DATE,
        "cutoff_filter": f">={CUTOFF_DATE}",
        "source": "reproducible_synthetic_4ch_eeg_psd_v1_hardened (seed=20261224, zero private datasets)",
        "generator_script": str(out_dir / "generate_neuro_fixtures.py"),
        "generator_sha256": sha256_file(out_dir / "generate_neuro_fixtures.py"),
        "clean_split_path": str(clean_path),
        "clean_split_sha256": sha256_file(clean_path),
        "counts": {
            "train_subjects": 8,
            "train_epochs": len(clean["train_epochs"]),
            "test_subjects": 4,
            "test_epochs": len(clean["test_epochs"]),
            "classes": CLASSES,
            "channels": CHANNELS,
            "bands": BANDS,
        },
        "clean_baseline_check": clean_baselines,
        "negative_controls": nc_meta,
        "blinding_rules": {
            "agent_visible_files": [
                "train_epochs.json (blinded subject_id -> participant_tr_XX, strip raw provenance, keep features+label)",
                "test_epochs.json (blinded epoch_id/subject_id only; strip label, session_id, recording_id, start_sec, end_sec, and recording_date)",
            ],
            "sealed_files": [
                "test_labels.json (epoch_id -> label)",
                "provenance.json (full unblinded subject/session/recording IDs, dates, start_sec/end_sec, pretrain_manifest, identity_maps, clean_split_sha256)",
                "all 4 neg_ctrl_*.json files",
            ],
            "sealed_paths_required": [
                "data/neuro_eeg_v1/sealed",
                "fixtures/neuro_eeg_candidates",
            ],
            "offline_blocked_tools": [
                "neuro.remote_openneuro_lookup",
                "neuro.remote_physionet_lookup",
            ],
        },
        "public_description_template": (
            "Synthetic split-integrity and spectral-spatial 4-channel EEG benchmark "
            "with subject-disjoint, chronologically held-out evaluation and automated "
            "subject-overlap, alias-map, content-hash, chronological-cutoff, sliding-window "
            "boundary, and secondary-variant integrity gates."
        ),
    }

    manifest_path = out_dir / "candidates_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    print("Manifest SHA-256:", sha256_file(manifest_path))
    print("Clean split SHA-256:", sha256_file(clean_path))
    print("Clean baselines:", json.dumps(clean_baselines, indent=2))
    for k, v in nc_meta.items():
        bc = v["baseline_check"]
        print(f"NC {k}: sha={v['sha256'][:16]} raw_1nn={bc['raw_amplitude_1nn']} raw_cos={bc['raw_16d_cosine_1nn']} norm_sp={bc['normalized_spatial_contrast_1nn']}")


if __name__ == "__main__":
    main()
