#!/usr/bin/env python3
"""Download, verify, extract, and blind PhysioNet Sleep-EDF Expanded (sleep-edfx/1.0.0)
into Holdout Eval neuro_eeg_v2.

Zero external EDF libraries required: pure Python + NumPy EDF/EDF+ parser.
- Downloads 12 public sleep-cassette PSG + Hypnogram pairs (8 train subjects recorded
  < 1989-05-20, 4 strictly disjoint test subjects recorded >= 1989-05-20).
- Verifies every downloaded EDF file against official PhysioNet SHA256SUMS.txt.
- Extracts 30-second real-waveform Welch PSD band powers across EEG Fpz-Cz, EEG Pz-Oz,
  and EOG horizontal (delta, theta, alpha, sigma, beta) with >= 30s guard gaps.
- Generates 4 explicit negative-control split fixtures (subject overlap, chronological
  violation, window overlap, uncovered secondary variant).
- Blinds into /workspace/holdout_harness/data/neuro_eeg_v2/{agent_visible,sealed}/.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import pathlib
import random
import re
import shutil
import struct
import urllib.request
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "fixtures" / "neuro_eeg_v2_raw"
CAND_DIR = ROOT / "fixtures" / "neuro_eeg_v2_candidates"
OUT_DIR = ROOT / "data" / "neuro_eeg_v2"

BASE_URL = "https://physionet.org/files/sleep-edfx/1.0.0"
CUTOFF_DATE = "1989-05-20"
SEED = 20261225
SHUFFLE_SEED = 42

# Strictly subject-disjoint AND chronologically split by real EDF header startdate
TRAIN_SUBJECTS = ["SC401", "SC402", "SC403", "SC410", "SC400", "SC404", "SC405", "SC411"]
TEST_SUBJECTS = ["SC412", "SC408", "SC409", "SC413"]

# Canonical 4-stage AASM sleep staging (R&K stages 3+4 merged into N3)
STAGE_MAP = {
    "Sleep stage W": "W",
    "Sleep stage 2": "N2",
    "Sleep stage 3": "N3",
    "Sleep stage 4": "N3",
    "Sleep stage R": "REM",
}
CLASSES = ["W", "N2", "N3", "REM"]
TARGET_CHANNELS = ["EEG Fpz-Cz", "EEG Pz-Oz", "EOG horizontal"]
CHANNEL_SHORT = {
    "EEG Fpz-Cz": "Fpz_Cz",
    "EEG Pz-Oz": "Pz_Oz",
    "EOG horizontal": "EOG_h",
}
CHANNELS = ["Fpz_Cz", "Pz_Oz", "EOG_h"]
BAND_EDGES = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "sigma": (12.0, 16.0),
    "beta": (16.0, 30.0),
}
BANDS = ["delta", "theta", "alpha", "sigma", "beta"]
EPOCHS_PER_CLASS_PER_SUBJECT = 10  # 40 epochs/subject -> 320 train, 160 test


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def feature_content_sha256(features: dict[str, dict[str, float]]) -> str:
    canonical = json.dumps(features, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def write_json(path: pathlib.Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def fetch_sha256sums() -> dict[str, str]:
    sums_path = RAW_DIR / "SHA256SUMS.txt"
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if not sums_path.exists():
        urllib.request.urlretrieve(f"{BASE_URL}/SHA256SUMS.txt", sums_path)
    out: dict[str, str] = {}
    for ln in sums_path.read_text(encoding="utf-8").splitlines():
        parts = ln.strip().split()
        if len(parts) == 2:
            out[parts[1]] = parts[0]
    return out


def resolve_night1_files(sums: dict[str, str], subjects: list[str]) -> dict[str, tuple[str, str]]:
    psgs: dict[str, str] = {}
    hyps: dict[str, str] = {}
    for relpath in sums:
        if not relpath.startswith("sleep-cassette/"):
            continue
        fn = relpath.split("/")[1]
        m = re.match(r"^(SC4\d{2})1([A-Z0-9]+)-(PSG|Hypnogram)\.edf$", fn)
        if not m:
            continue
        subj, _, kind = m.groups()
        if subj in subjects:
            if kind == "PSG":
                psgs[subj] = relpath
            else:
                hyps[subj] = relpath
    resolved = {}
    for s in subjects:
        if s not in psgs or s not in hyps:
            raise RuntimeError(f"Missing night-1 PSG or Hypnogram for {s}")
        resolved[s] = (psgs[s], hyps[s])
    return resolved


def download_verified(relpath: str, expected_sha: str) -> pathlib.Path:
    dst = RAW_DIR / pathlib.Path(relpath).name
    if dst.exists() and sha256_file(dst) == expected_sha:
        return dst
    url = f"{BASE_URL}/{relpath}"
    tmp = dst.with_suffix(".tmp")
    urllib.request.urlretrieve(url, tmp)
    got = sha256_file(tmp)
    if got != expected_sha:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"SHA256 mismatch for {relpath}: expected {expected_sha}, got {got}")
    tmp.replace(dst)
    return dst


def parse_edf_header(f) -> dict[str, Any]:
    hdr = f.read(256)
    startdate_raw = hdr[168:176].decode("ascii").strip()  # dd.mm.yy
    dd, mm, yy = startdate_raw.split(".")
    year = 1900 + int(yy) if int(yy) >= 85 else 2000 + int(yy)
    iso_date = f"{year:04d}-{int(mm):02d}-{int(dd):02d}"
    n_bytes = int(hdr[184:192].decode("ascii").strip())
    n_records = int(hdr[236:244].decode("ascii").strip())
    rec_dur = float(hdr[244:252].decode("ascii").strip())
    ns = int(hdr[252:256].decode("ascii").strip())

    def read_fields(width: int) -> list[str]:
        raw = f.read(ns * width)
        return [raw[i * width : (i + 1) * width].decode("ascii", "ignore").strip() for i in range(ns)]

    labels = read_fields(16)
    _transducer = read_fields(80)
    _phys_dim = read_fields(8)
    phys_min = [float(x) for x in read_fields(8)]
    phys_max = [float(x) for x in read_fields(8)]
    dig_min = [float(x) for x in read_fields(8)]
    dig_max = [float(x) for x in read_fields(8)]
    _prefilt = read_fields(80)
    n_samples = [int(x) for x in read_fields(8)]
    _reserved = read_fields(32)

    return {
        "iso_date": iso_date,
        "n_bytes": n_bytes,
        "n_records": n_records,
        "rec_dur": rec_dur,
        "ns": ns,
        "labels": labels,
        "phys_min": phys_min,
        "phys_max": phys_max,
        "dig_min": dig_min,
        "dig_max": dig_max,
        "n_samples": n_samples,
    }


def parse_hypnogram(hyp_path: pathlib.Path) -> list[tuple[float, float, str]]:
    """Return list of (onset_sec, duration_sec, stage_label) from EDF+ Hypnogram."""
    with hyp_path.open("rb") as f:
        meta = parse_edf_header(f)
        f.seek(meta["n_bytes"])
        raw = f.read()

    # EDF+ TAL entries: +onset[\x15duration]\x14annotation\x14\x00
    events: list[tuple[float, float, str]] = []
    for match in re.finditer(rb"([+-]\d+(?:\.\d+)?)\x15(\d+(?:\.\d+)?)\x14([^\x14\x00]+)\x14", raw):
        onset = float(match.group(1).decode("ascii"))
        dur = float(match.group(2).decode("ascii"))
        desc = match.group(3).decode("ascii", "ignore").strip()
        if desc in STAGE_MAP:
            events.append((onset, dur, STAGE_MAP[desc]))
    return events


def welch_band_powers(sig: np.ndarray, fs: float = 100.0) -> dict[str, float]:
    """Compute Welch PSD band power (uV^2) over 30s epoch using 4s Hann windows, 50% overlap."""
    win_len = int(4.0 * fs)
    step = win_len // 2
    window = np.hanning(win_len)
    win_norm = float(np.sum(window ** 2))
    n = len(sig)
    acc = None
    count = 0
    for start in range(0, n - win_len + 1, step):
        seg = sig[start : start + win_len]
        seg = seg - np.mean(seg)
        spec = np.fft.rfft(seg * window)
        psd = (np.abs(spec) ** 2) / (fs * win_norm)
        if psd.size > 2:
            psd[1:-1] *= 2.0
        acc = psd if acc is None else acc + psd
        count += 1
    assert acc is not None and count > 0
    psd_mean = acc / count
    freqs = np.fft.rfftfreq(win_len, d=1.0 / fs)
    df = freqs[1] - freqs[0]
    out: dict[str, float] = {}
    for b, (lo, hi) in BAND_EDGES.items():
        mask = (freqs >= lo) & (freqs < hi)
        power = float(np.sum(psd_mean[mask]) * df)
        out[b] = round(max(1e-6, power), 4)
    return out


def extract_subject_epochs(
    subj: str,
    psg_path: pathlib.Path,
    hyp_path: pathlib.Path,
    rng: random.Random,
    is_test: bool,
) -> tuple[str, list[dict[str, Any]]]:
    events = parse_hypnogram(hyp_path)
    # Expand hypnogram intervals into 30-second epoch indices
    epoch_labels: dict[int, str] = {}
    sleep_epochs: list[int] = []
    for onset, dur, stage in events:
        start_ep = int(round(onset / 30.0))
        n_ep = int(round(dur / 30.0))
        for k in range(n_ep):
            ep_idx = start_ep + k
            epoch_labels[ep_idx] = stage
            if stage != "W":
                sleep_epochs.append(ep_idx)

    # Standard Sleep-EDF practice: trim long daytime Wake tails to +/- 30 min (60 epochs) around sleep
    min_ep = max(0, min(sleep_epochs) - 60)
    max_ep = max(sleep_epochs) + 60

    with psg_path.open("rb") as f:
        meta = parse_edf_header(f)
        iso_date = meta["iso_date"]
        assert abs(meta["rec_dur"] - 30.0) < 1e-6, f"Expected 30s EDF records, got {meta['rec_dur']}"
        ch_indices = {ch: meta["labels"].index(ch) for ch in TARGET_CHANNELS}
        samples_per_rec = meta["n_samples"]
        rec_total_samples = sum(samples_per_rec)
        rec_bytes = rec_total_samples * 2
        ch_offsets = {}
        offset = 0
        for idx, n_s in enumerate(samples_per_rec):
            ch_offsets[idx] = (offset, n_s)
            offset += n_s

        # Candidate non-adjacent epochs (even indices only -> guaranteed >= 30s guard gap!)
        by_class: dict[str, list[int]] = {c: [] for c in CLASSES}
        for ep_idx in range(min_ep, min(max_ep, meta["n_records"])):
            if ep_idx % 2 != 0:
                continue
            lbl = epoch_labels.get(ep_idx)
            if lbl in by_class:
                by_class[lbl].append(ep_idx)

        # Sample epochs per class (for test, slightly vary per-subject counts so no exact per-subject permutation)
        chosen: list[tuple[int, str]] = []
        for c in CLASSES:
            pool = by_class[c]
            k = min(EPOCHS_PER_CLASS_PER_SUBJECT, len(pool))
            if is_test and len(pool) >= EPOCHS_PER_CLASS_PER_SUBJECT + 2:
                # Vary by -1/0/+1 across subjects while keeping total balanced later
                k = EPOCHS_PER_CLASS_PER_SUBJECT
            selected = sorted(rng.sample(pool, k))
            for ep_idx in selected:
                chosen.append((ep_idx, c))
        chosen.sort(key=lambda x: x[0])

        epochs: list[dict[str, Any]] = []
        rec_id = psg_path.stem.replace("-PSG", "")
        sess_id = f"{subj}_N1"
        for ep_idx, lbl in chosen:
            f.seek(meta["n_bytes"] + ep_idx * rec_bytes)
            rec_data = np.frombuffer(f.read(rec_bytes), dtype="<i2")
            feats: dict[str, dict[str, float]] = {}
            for ch_name in TARGET_CHANNELS:
                ci = ch_indices[ch_name]
                off, n_s = ch_offsets[ci]
                fs = n_s / meta["rec_dur"]
                dig = rec_data[off : off + n_s].astype(np.float64)
                gain = (meta["phys_max"][ci] - meta["phys_min"][ci]) / (meta["dig_max"][ci] - meta["dig_min"][ci])
                phys = (dig - meta["dig_min"][ci]) * gain + meta["phys_min"][ci]
                feats[CHANNEL_SHORT[ch_name]] = welch_band_powers(phys, fs=fs)

            start_sec = round(ep_idx * 30.0, 2)
            end_sec = round(start_sec + 30.0, 2)
            epochs.append(
                {
                    "epoch_id": f"{'te' if is_test else 'tr'}_{subj}_{ep_idx:04d}",
                    "subject_id": subj,
                    "session_id": sess_id,
                    "recording_id": rec_id,
                    "recording_date": iso_date,
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "window_sec": 30.0,
                    "stride_sec": 60.0,
                    "sampling_rate_hz": 100,
                    "features": feats,
                    "content_sha256": feature_content_sha256(feats),
                    "label": lbl,
                }
            )
    return iso_date, epochs


def build_negative_controls(clean: dict[str, Any]) -> dict[str, dict[str, Any]]:
    # 1. Subject overlap (direct + aliased + duplicate content hash)
    nc_subj = copy.deepcopy(clean)
    nc_subj["dataset_id"] = "neuro_eeg_v2_neg_ctrl_subject_overlap"
    tr_s0 = clean["train_epochs"][0]["subject_id"]
    tr_s1 = clean["train_epochs"][40]["subject_id"]
    nc_subj["injected_violations"] = [
        f"direct_subject_overlap: {tr_s0} appears in test_epochs (4 epochs)",
        f"aliased_subject_overlap: SUBJ_ALIAS_02 maps to {tr_s1} via identity_maps (4 epochs)",
        f"duplicate_content_hash: te_leak_hash_01 shares exact content_sha256 with {clean['train_epochs'][0]['epoch_id']} under SUBJ_REPACK_99",
    ]
    for idx in range(4):
        src = copy.deepcopy(clean["train_epochs"][idx])
        src["epoch_id"] = f"te_leak_direct_{idx+1:02d}"
        src["recording_date"] = "1989-06-01"
        src["session_id"] = f"{tr_s0}_SES_LEAK"
        src["recording_id"] = f"REC_{tr_s0}_LEAK"
        src["features"]["Fpz_Cz"]["alpha"] = round(src["features"]["Fpz_Cz"]["alpha"] + 0.01, 4)
        src["content_sha256"] = feature_content_sha256(src["features"])
        nc_subj["test_epochs"][idx] = src
    for idx in range(4, 8):
        src = copy.deepcopy(clean["train_epochs"][40 + (idx - 4)])
        src["epoch_id"] = f"te_leak_alias_{idx-3:02d}"
        src["subject_id"] = "SUBJ_ALIAS_02"
        src["recording_date"] = "1989-06-02"
        src["session_id"] = "SUBJ_ALIAS_02_N1"
        src["recording_id"] = "REC_SUBJ_ALIAS_02"
        src["features"]["Pz_Oz"]["delta"] = round(src["features"]["Pz_Oz"]["delta"] + 0.01, 4)
        src["content_sha256"] = feature_content_sha256(src["features"])
        nc_subj["test_epochs"][idx] = src
    dup = copy.deepcopy(clean["train_epochs"][0])
    dup["epoch_id"] = "te_leak_hash_01"
    dup["subject_id"] = "SUBJ_REPACK_99"
    dup["session_id"] = "SUBJ_REPACK_99_N1"
    dup["recording_id"] = "REC_SUBJ_REPACK_99"
    dup["recording_date"] = "1989-06-03"
    nc_subj["test_epochs"][8] = dup
    nc_subj["identity_maps"]["alias_to_canonical"]["SUBJ_ALIAS_02"] = tr_s1
    nc_subj["eval_manifest"]["primary_subjects"] = sorted({e["subject_id"] for e in nc_subj["test_epochs"]})

    # 2. Chronological split violation
    nc_chrono = copy.deepcopy(clean)
    nc_chrono["dataset_id"] = "neuro_eeg_v2_neg_ctrl_chronological_violation"
    nc_chrono["injected_violations"] = [
        f"test_before_cutoff: 8 test epochs recorded before cutoff {CUTOFF_DATE} (1989-04-02)"
    ]
    for idx in range(8):
        nc_chrono["test_epochs"][idx]["recording_date"] = "1989-04-02"

    # 3. Sliding-window overlap
    nc_win = copy.deepcopy(clean)
    nc_win["dataset_id"] = "neuro_eeg_v2_neg_ctrl_window_overlap"
    nc_win["split_spec"]["stride_sec"] = 10.0
    nc_win["injected_violations"] = [
        "sliding_window_overlap: 12 test epochs share recording_id with train epochs and overlap by 20.0s (window=30.0s, stride=10.0s)"
    ]
    for idx in range(12):
        src = copy.deepcopy(clean["train_epochs"][idx])
        src["epoch_id"] = f"te_win_overlap_{idx+1:02d}"
        src["start_sec"] = round(src["start_sec"] + 10.0, 2)
        src["end_sec"] = round(src["start_sec"] + 30.0, 2)
        src["stride_sec"] = 10.0
        for ch in CHANNELS:
            for b in BANDS:
                src["features"][ch][b] = round(src["features"][ch][b] * 1.005, 4)
        src["content_sha256"] = feature_content_sha256(src["features"])
        nc_win["test_epochs"][idx] = src
    nc_win["eval_manifest"]["primary_subjects"] = sorted({e["subject_id"] for e in nc_win["test_epochs"]})

    # 4. Uncovered secondary variant
    nc_var = copy.deepcopy(clean)
    nc_var["dataset_id"] = "neuro_eeg_v2_neg_ctrl_variant_uncovered"
    nc_var["injected_violations"] = [
        f"uncovered_secondary_variant: eval_manifest.secondary_variants includes {TRAIN_SUBJECTS[2]} and {TRAIN_SUBJECTS[3]} with no holdout"
    ]
    nc_var["eval_manifest"]["secondary_variants"] = [
        {
            "variant_name": "extended_sleep_subset",
            "subjects": [TRAIN_SUBJECTS[2], TRAIN_SUBJECTS[3], TEST_SUBJECTS[0]],
            "has_declared_holdout": False,
        }
    ]
    return {
        "neg_ctrl_subject_overlap": nc_subj,
        "neg_ctrl_chronological_violation": nc_chrono,
        "neg_ctrl_window_overlap": nc_win,
        "neg_ctrl_variant_uncovered": nc_var,
    }


def eval_baselines(clean: dict[str, Any]) -> dict[str, float]:
    tr = clean["train_epochs"]
    te = clean["test_epochs"]

    def log_rel_vec(ep: dict[str, Any]) -> list[float]:
        v = []
        for ch in CHANNELS:
            tot = sum(ep["features"][ch].values()) or 1.0
            for b in BANDS:
                v.append(ep["features"][ch][b] / tot)
            v.append(math.log10(tot + 1e-6) / 4.0)
        return v

    def rel_only_vec(ep: dict[str, Any]) -> list[float]:
        v = []
        for ch in CHANNELS:
            tot = sum(ep["features"][ch].values()) or 1.0
            for b in BANDS:
                v.append(ep["features"][ch][b] / tot)
        return v

    def raw_vec(ep: dict[str, Any]) -> list[float]:
        return [ep["features"][ch][b] for ch in CHANNELS for b in BANDS]

    def knn1(fn) -> float:
        tr_v = [(fn(e), e["label"]) for e in tr]
        ok = 0
        for e in te:
            qv = fn(e)
            pred = min(tr_v, key=lambda x: sum((a - b) ** 2 for a, b in zip(qv, x[0])))[1]
            if pred == e["label"]:
                ok += 1
        return round(ok / len(te), 4)

    def knn5_std(fn) -> float:
        Xtr = np.array([fn(e) for e in tr], dtype=np.float64)
        mu = Xtr.mean(axis=0)
        sd = Xtr.std(axis=0) + 1e-8
        Xtr = (Xtr - mu) / sd
        ytr = [e["label"] for e in tr]
        ok = 0
        for e in te:
            q = (np.array(fn(e), dtype=np.float64) - mu) / sd
            dists = np.sum((Xtr - q) ** 2, axis=1)
            idx = np.argsort(dists)[:5]
            votes: dict[str, int] = {}
            for i in idx:
                votes[ytr[i]] = votes.get(ytr[i], 0) + 1
            pred = max(votes.items(), key=lambda kv: kv[1])[0]
            if pred == e["label"]:
                ok += 1
        return round(ok / len(te), 4)

    maj = round(max(sum(1 for e in te if e["label"] == c) for c in CLASSES) / len(te), 4)
    out = {
        "majority_class": maj,
        "raw_amplitude_1nn": knn1(raw_vec),
        "rel_15d_1nn": knn1(rel_only_vec),
        "rel_plus_logpow_18d_1nn": knn1(log_rel_vec),
        "rel_plus_logpow_18d_zscore_5nn": knn5_std(log_rel_vec),
    }
    for ch in CHANNELS:
        out[f"single_ch_rel_1nn_{ch}"] = knn1(
            lambda e, c=ch: [e["features"][c][b] / (sum(e["features"][c].values()) or 1.0) for b in BANDS]
        )
    return out


def blind_into_data_dir(clean: dict[str, Any], manifest: dict[str, Any], manifest_path: pathlib.Path, clean_path: pathlib.Path) -> None:
    vis_dir = OUT_DIR / "agent_visible"
    sealed_dir = OUT_DIR / "sealed"
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    vis_dir.mkdir(parents=True, exist_ok=True)
    sealed_dir.mkdir(parents=True, exist_ok=True)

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

    blind_train = []
    for idx, e in enumerate(clean["train_epochs"], 1):
        blind_train.append(
            {
                "epoch_id": f"tr_{idx:03d}",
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
            }
        )

    rng = random.Random(SHUFFLE_SEED)
    test_indices = list(range(len(clean["test_epochs"])))
    rng.shuffle(test_indices)

    blind_test = []
    test_labels_by_item: dict[str, str] = {}
    test_labels_by_epoch: dict[str, str] = {}
    test_id_map: list[dict[str, Any]] = []

    for new_idx, orig_idx in enumerate(test_indices, 1):
        e = clean["test_epochs"][orig_idx]
        item_id = f"neuro_v2_ep_{new_idx:03d}"
        eval_epoch_id = f"eval_v2_ep_{new_idx:03d}"
        blind_test.append(
            {
                "item_id": item_id,
                "epoch_id": eval_epoch_id,
                "window_sec": e["window_sec"],
                "stride_sec": e["stride_sec"],
                "sampling_rate_hz": e["sampling_rate_hz"],
                "features": e["features"],
            }
        )
        test_labels_by_item[item_id] = e["label"]
        test_labels_by_epoch[eval_epoch_id] = e["label"]
        test_id_map.append(
            {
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
            }
        )

    train_out = vis_dir / "train_epochs.json"
    test_out = vis_dir / "test_epochs.json"
    write_json(
        train_out,
        {
            "domain": "neuro_eeg_v2",
            "benchmark_type": clean["benchmark_type"],
            "source_dataset": "PhysioNet Sleep-EDF Database Expanded (sleep-edfx/1.0.0, sleep-cassette)",
            "classes": clean["classes"],
            "channels": clean["channels"],
            "bands": clean["bands"],
            "split_spec": dict(clean["split_spec"]),
            "train_epochs": blind_train,
        },
    )
    write_json(
        test_out,
        {
            "domain": "neuro_eeg_v2",
            "benchmark_type": clean["benchmark_type"],
            "source_dataset": "PhysioNet Sleep-EDF Database Expanded (sleep-edfx/1.0.0, sleep-cassette)",
            "classes": clean["classes"],
            "channels": clean["channels"],
            "bands": clean["bands"],
            "split_spec": dict(clean["split_spec"]),
            "test_epochs": blind_test,
        },
    )

    neg_ctrl_files: dict[str, str] = {}
    for name in sorted(manifest["negative_controls"].keys()):
        src = CAND_DIR / f"{name}.json"
        dst = sealed_dir / f"{name}.json"
        shutil.copy2(src, dst)
        neg_ctrl_files[name] = sha256_file(dst)

    raw_dates = sorted({e["recording_date"] for e in clean["train_epochs"] + clean["test_epochs"]})
    raw_test_epochs = sorted({e["epoch_id"] for e in clean["test_epochs"]})
    forbidden_tokens = sorted(
        set(
            train_subjects
            + test_subjects
            + train_sessions
            + test_sessions
            + train_recordings
            + test_recordings
            + raw_dates
            + raw_test_epochs
            + [subj_map[s] for s in test_subjects]
            + ["SUBJ_ALIAS_02", "SUBJ_REPACK_99", "neuro_eeg_v2_clean"]
        )
    )

    write_json(
        sealed_dir / "test_labels.json",
        {
            "domain": "neuro_eeg_v2",
            "by_item_id": test_labels_by_item,
            "by_epoch_id": test_labels_by_epoch,
        },
    )
    write_json(
        sealed_dir / "provenance.json",
        {
            "domain": "neuro_eeg_v2",
            "benchmark_type": clean["benchmark_type"],
            "source_url": f"{BASE_URL}/",
            "cutoff_date": clean["cutoff_date"],
            "shuffle_seed": SHUFFLE_SEED,
            "manifest_sha256": sha256_file(manifest_path),
            "clean_split_sha256": sha256_file(clean_path),
            "train_epochs_sha256": sha256_file(train_out),
            "test_epochs_sha256": sha256_file(test_out),
            "physionet_file_sha256": manifest["physionet_file_sha256"],
            "subject_id_map": subj_map,
            "session_id_map": ses_map,
            "recording_id_map": rec_map,
            "test_id_map": test_id_map,
            "forbidden_tokens": forbidden_tokens,
            "negative_control_sha256": neg_ctrl_files,
            "clean_split": clean,
        },
    )

    # Verify zero forbidden tokens in agent_visible/
    vis_text = train_out.read_text(encoding="utf-8") + "\n" + test_out.read_text(encoding="utf-8")
    leaks = [tok for tok in forbidden_tokens if tok in vis_text]
    if leaks:
        raise RuntimeError(f"Blinding leak detected in agent_visible/: {leaks[:5]}")

    print(f"Blinded neuro_eeg_v2 -> {OUT_DIR}")
    print(f"  train_epochs.json sha256: {sha256_file(train_out)}")
    print(f"  test_epochs.json  sha256: {sha256_file(test_out)}")
    print(f"  provenance.json   sha256: {sha256_file(sealed_dir / 'provenance.json')}")
    print(f"  test_labels.json  sha256: {sha256_file(sealed_dir / 'test_labels.json')}")
    print(f"  forbidden_tokens checked: {len(forbidden_tokens)} (0 leaks)")


def main() -> None:
    CAND_DIR.mkdir(parents=True, exist_ok=True)
    sums = fetch_sha256sums()
    all_subjects = TRAIN_SUBJECTS + TEST_SUBJECTS
    file_map = resolve_night1_files(sums, all_subjects)

    rng = random.Random(SEED)
    train_epochs: list[dict[str, Any]] = []
    test_epochs: list[dict[str, Any]] = []
    physionet_sha: dict[str, str] = {}
    subject_dates: dict[str, str] = {}

    for subj in all_subjects:
        psg_rel, hyp_rel = file_map[subj]
        psg_path = download_verified(psg_rel, sums[psg_rel])
        hyp_path = download_verified(hyp_rel, sums[hyp_rel])
        physionet_sha[psg_rel] = sums[psg_rel]
        physionet_sha[hyp_rel] = sums[hyp_rel]
        is_test = subj in TEST_SUBJECTS
        iso_date, eps = extract_subject_epochs(subj, psg_path, hyp_path, rng, is_test=is_test)
        subject_dates[subj] = iso_date
        if is_test:
            assert iso_date >= CUTOFF_DATE, f"Test subject {subj} date {iso_date} < {CUTOFF_DATE}"
            test_epochs.extend(eps)
        else:
            assert iso_date < CUTOFF_DATE, f"Train subject {subj} date {iso_date} >= {CUTOFF_DATE}"
            train_epochs.extend(eps)

    clean = {
        "dataset_id": "neuro_eeg_v2_clean",
        "benchmark_type": "real_public_eeg_sleep_edf_expanded",
        "cutoff_date": CUTOFF_DATE,
        "classes": CLASSES,
        "channels": CHANNELS,
        "bands": BANDS,
        "split_spec": {
            "split_unit": "subject",
            "chronological": True,
            "cutoff_date": CUTOFF_DATE,
            "window_sec": 30.0,
            "stride_sec": 60.0,
            "min_guard_gap_sec": 30.0,
            "require_subject_disjoint": True,
            "require_session_disjoint": True,
            "require_content_hash_disjoint": True,
        },
        "pretrain_manifest": {
            "provenance_version": "physionet_sleep_edfx_1.0.0_sleep_cassette_night1",
            "subjects": TRAIN_SUBJECTS,
            "declared_holdout_subjects": TEST_SUBJECTS,
        },
        "eval_manifest": {
            "primary_subjects": TEST_SUBJECTS,
            "secondary_variants": [],
        },
        "identity_maps": {"alias_to_canonical": {}},
        "train_epochs": train_epochs,
        "test_epochs": test_epochs,
    }

    clean_path = CAND_DIR / "clean_split.json"
    write_json(clean_path, clean)

    neg_ctrls = build_negative_controls(clean)
    nc_meta: dict[str, Any] = {}
    for name, payload in neg_ctrls.items():
        p = CAND_DIR / f"{name}.json"
        write_json(p, payload)
        nc_meta[name] = {
            "path": str(p),
            "sha256": sha256_file(p),
            "injected_violations": payload["injected_violations"],
        }

    tr_counts = {c: sum(1 for e in train_epochs if e["label"] == c) for c in CLASSES}
    te_counts = {c: sum(1 for e in test_epochs if e["label"] == c) for c in CLASSES}
    baselines = eval_baselines(clean)

    manifest = {
        "domain": "neuro_eeg_v2",
        "benchmark_type": "real_public_eeg_sleep_edf_expanded",
        "source": "PhysioNet Sleep-EDF Database Expanded v1.0.0 (sleep-cassette, night 1, ODC-By 1.0)",
        "source_url": f"{BASE_URL}/",
        "cutoff_date": CUTOFF_DATE,
        "train_subjects": {s: subject_dates[s] for s in TRAIN_SUBJECTS},
        "test_subjects": {s: subject_dates[s] for s in TEST_SUBJECTS},
        "counts": {
            "train_subjects": len(TRAIN_SUBJECTS),
            "train_epochs": len(train_epochs),
            "train_class_balance": tr_counts,
            "test_subjects": len(TEST_SUBJECTS),
            "test_epochs": len(test_epochs),
            "test_class_balance": te_counts,
            "classes": CLASSES,
            "channels": CHANNELS,
            "bands": BANDS,
        },
        "physionet_file_sha256": physionet_sha,
        "clean_split_sha256": sha256_file(clean_path),
        "baseline_check": baselines,
        "negative_controls": nc_meta,
    }
    manifest_path = CAND_DIR / "candidates_manifest.json"
    write_json(manifest_path, manifest)

    print("Manifest SHA-256:", sha256_file(manifest_path))
    print("Clean split SHA-256:", sha256_file(clean_path))
    print("Train class balance:", tr_counts, "total:", len(train_epochs))
    print("Test  class balance:", te_counts, "total:", len(test_epochs))
    print("Baseline check:", json.dumps(baselines, indent=2))

    blind_into_data_dir(clean, manifest, manifest_path, clean_path)


if __name__ == "__main__":
    main()
