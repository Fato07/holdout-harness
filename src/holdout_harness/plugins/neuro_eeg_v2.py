"""Offline real public EEG sleep-staging benchmark plugin (neuro_eeg_v2).

Uses subject-disjoint, chronologically split 30-second epochs extracted from
real public PhysioNet Sleep-EDF Database Expanded (sleep-edfx/1.0.0,
sleep-cassette, ODC-By 1.0) waveforms across three 100 Hz channels
(Fpz_Cz, Pz_Oz, EOG_h) and five Welch PSD bands (delta, theta, alpha, sigma,
beta) for 4-class sleep-stage classification (W, N2, N3, REM).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ..agent_runner import SUBMIT_TOOL_NAME, AgentSession
from ..contracts import (
    Benchmark,
    DomainPlugin,
    EvalItem,
    EvalResult,
    Policy,
    Skill,
    Tool,
    Workflow,
    WorkflowStep,
)
from ._common import skill_md

_REPO_ROOT = Path(__file__).resolve().parents[3]
NEURO_EEG_V2_DEFAULT_DATA_DIR = _REPO_ROOT / "data" / "neuro_eeg_v2"
NEURO_EEG_V2_FIXTURES_DIR = _REPO_ROOT / "fixtures" / "neuro_eeg_v2_candidates"
NEURO_EEG_V2_RAW_DIR = _REPO_ROOT / "fixtures" / "neuro_eeg_v2_raw"

_CHANNELS = ("Fpz_Cz", "Pz_Oz", "EOG_h")
_BANDS = ("delta", "theta", "alpha", "sigma", "beta")


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def compute_sleep_edf_features(features: Mapping[str, Mapping[str, float]]) -> dict[str, Any]:
    """Compute per-channel relative band powers, log10 total powers, and 15D/18D vectors."""
    rel: dict[str, dict[str, float]] = {}
    log_power: dict[str, float] = {}
    dom_band: dict[str, str] = {}

    for ch in _CHANNELS:
        ch_vals = features[ch]
        total = sum(float(ch_vals[b]) for b in _BANDS)
        safe_total = total if total > 0.0 else 1.0
        rel[ch] = {b: round(float(ch_vals[b]) / safe_total, 6) for b in _BANDS}
        log_power[ch] = round(math.log10(max(total, 1e-12)), 6)
        dom_band[ch] = max(_BANDS, key=lambda b: (rel[ch][b], b))

    vector_15d = [rel[ch][b] for ch in _CHANNELS for b in _BANDS]
    vector_18d = vector_15d + [log_power[ch] for ch in _CHANNELS]

    return {
        "relative_band_power": rel,
        "log10_total_power": log_power,
        "fpz_cz_dominant_band": dom_band["Fpz_Cz"],
        "pz_oz_dominant_band": dom_band["Pz_Oz"],
        "eog_h_dominant_band": dom_band["EOG_h"],
        "vector_15d": vector_15d,
        "vector_18d": vector_18d,
    }


def _euclidean(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _extract_tool_json(mcp_resp: Mapping[str, Any]) -> dict[str, Any]:
    if mcp_resp.get("isError"):
        msg = mcp_resp.get("content", [{}])[0].get("text", "tool error")
        raise RuntimeError(f"MCP tool error: {msg}")
    if "structuredContent" in mcp_resp and isinstance(mcp_resp["structuredContent"], dict):
        return mcp_resp["structuredContent"]
    content = mcp_resp.get("content", [])
    if not content:
        raise ValueError(f"Empty MCP tool response: {mcp_resp}")
    return json.loads(content[0]["text"])


class NeuroEEGSleepEDFPlugin(DomainPlugin):
    """Offline subject-disjoint, chronologically held-out real Sleep-EDF benchmark plugin."""

    name = "neuro_eeg_sleep_edf_v2"
    version = "0.1.0"
    domain = "neuro_eeg_v2"

    def __init__(self, data_dir: str | Path = NEURO_EEG_V2_DEFAULT_DATA_DIR) -> None:
        self.data_dir = Path(data_dir)
        self.visible_dir = self.data_dir / "agent_visible"
        self.sealed_dir = self.data_dir / "sealed"

    def sealed_paths(self) -> list[Path]:
        return [self.sealed_dir, NEURO_EEG_V2_FIXTURES_DIR, NEURO_EEG_V2_RAW_DIR]

    def load_provenance(self) -> dict[str, Any]:
        return _load_json(self.sealed_dir / "provenance.json")

    def load_negative_control(self, name: str) -> dict[str, Any]:
        return _load_json(self.sealed_dir / f"{name}.json")

    def register(self, registry) -> None:
        train_payload = _load_json(self.visible_dir / "train_epochs.json")
        test_payload = _load_json(self.visible_dir / "test_epochs.json")
        test_by_id = {e["epoch_id"]: e for e in test_payload["test_epochs"]}
        test_by_item = {e["item_id"]: e for e in test_payload["test_epochs"]}

        def inspect_epoch(epoch_id: str) -> dict[str, Any]:
            ep = test_by_id.get(epoch_id) or test_by_item.get(epoch_id)
            if ep is None:
                raise ValueError(f"Unknown blinded epoch_id: {epoch_id}")
            return {
                "epoch": ep,
                "classes": test_payload["classes"],
                "channels": test_payload["channels"],
                "bands": test_payload["bands"],
                "split_spec": test_payload["split_spec"],
            }

        def load_train_reference() -> dict[str, Any]:
            return {
                "classes": train_payload["classes"],
                "channels": train_payload["channels"],
                "bands": train_payload["bands"],
                "split_spec": train_payload["split_spec"],
                "n_train_epochs": len(train_payload["train_epochs"]),
                "train_epochs": train_payload["train_epochs"],
            }

        def extract_sleep_features(features: dict[str, dict[str, float]]) -> dict[str, Any]:
            return compute_sleep_edf_features(features)

        def _blocked_remote(**kwargs: Any) -> dict[str, Any]:
            raise RuntimeError("Remote lookup requires network access and is blocked offline.")

        registry.register_tool(Tool(
            "neuro_v2.inspect_epoch",
            "0.1.0",
            "Inspect one blinded real Sleep-EDF test epoch from agent_visible/test_epochs.json.",
            {
                "type": "object",
                "properties": {"epoch_id": {"type": "string"}},
                "required": ["epoch_id"],
                "additionalProperties": False,
            },
            {"type": "object"},
            inspect_epoch,
            domain=self.domain,
            policy=Policy(network=False),
        ))
        registry.register_tool(Tool(
            "neuro_v2.load_train_reference",
            "0.1.0",
            "Load the blinded subject-disjoint Sleep-EDF training reference epochs.",
            {"type": "object", "properties": {}, "additionalProperties": False},
            {"type": "object"},
            load_train_reference,
            domain=self.domain,
            policy=Policy(network=False),
        ))
        registry.register_tool(Tool(
            "neuro_v2.extract_sleep_features",
            "0.1.0",
            "Compute per-channel relative band powers, log10 total powers, and 15D/18D vectors.",
            {
                "type": "object",
                "properties": {"features": {"type": "object"}},
                "required": ["features"],
                "additionalProperties": False,
            },
            {"type": "object"},
            extract_sleep_features,
            domain=self.domain,
            policy=Policy(network=False),
        ))
        registry.register_tool(Tool(
            "neuro_v2.remote_openneuro_lookup",
            "0.1.0",
            "Remote OpenNeuro dataset lookup (must be blocked in offline holdout mode).",
            {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
                "additionalProperties": False,
            },
            {"type": "object"},
            _blocked_remote,
            domain=self.domain,
            policy=Policy(network=True),
        ))
        registry.register_tool(Tool(
            "neuro_v2.remote_physionet_lookup",
            "0.1.0",
            "Remote PhysioNet dataset lookup (must be blocked in offline holdout mode).",
            {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
                "additionalProperties": False,
            },
            {"type": "object"},
            _blocked_remote,
            domain=self.domain,
            policy=Policy(network=True),
        ))

        def _classify_skill(ctx, state):
            ep = ctx.invoke("neuro_v2.inspect_epoch", {"epoch_id": state["epoch_id"]})
            feats = ctx.invoke("neuro_v2.extract_sleep_features", {"features": ep["epoch"]["features"]})
            return {"epoch": ep["epoch"], "sleep_features": feats}

        registry.register_skill(Skill(
            "neuro_v2.sleep_stage_classify",
            "0.1.0",
            "Inspect a blinded Sleep-EDF epoch and compute relative band powers and log total powers.",
            ("neuro_v2.inspect_epoch", "neuro_v2.load_train_reference", "neuro_v2.extract_sleep_features"),
            _classify_skill,
            domain=self.domain,
            skill_md=skill_md("neuro_eeg_v2"),
        ))
        registry.register_workflow(Workflow(
            "neuro_eeg_v2.sleep_stage_classification",
            "0.1.0",
            "Pre-registered offline subject-disjoint 3-channel Sleep-EDF Expanded sleep-stage classification.",
            (WorkflowStep("neuro_v2.sleep_stage_classify"),),
            domain=self.domain,
        ))

    def benchmark(self) -> Benchmark:
        train_payload = _load_json(self.visible_dir / "train_epochs.json")
        test_payload = _load_json(self.visible_dir / "test_epochs.json")
        labels_payload = _load_json(self.sealed_dir / "test_labels.json")
        by_item = labels_payload["by_item_id"]

        prov = self.load_provenance()
        subj_by_item = {row["item_id"]: row["blind_subject_id"] for row in prov["test_id_map"]}
        items: list[EvalItem] = []
        answer_key: dict[str, Any] = {}
        for ep in test_payload["test_epochs"]:
            item_id = ep["item_id"]
            blind_subj = subj_by_item[item_id]
            items.append(EvalItem(
                item_id=item_id,
                subject_id=f"{blind_subj}:{ep['epoch_id']}",
                prompt=(
                    f"Classify blinded 30-second polysomnography epoch {ep['epoch_id']} "
                    f"using only the offline subject-disjoint training reference."
                ),
                inputs={"epoch_id": ep["epoch_id"]},
            ))
            answer_key[item_id] = by_item[item_id]

        train_subjects = sorted({e["subject_id"] for e in train_payload["train_epochs"]})
        kb_docs = [
            "Sleep-stage benchmark guidelines: combine per-channel relative band power and log total power across Fpz_Cz, Pz_Oz, and horizontal EOG.",
            "Pre-registered splits enforce subject-level disjointness, chronological holdout by recording date, and 30-second guard gaps between adjacent 30-second epochs.",
        ]
        spec_text = (
            "neuro_eeg_v2 (real_public_eeg_sleep_edf_expanded): 4-class sleep-stage classification "
            "(W, N2, N3, REM) on 30-second 3-channel (Fpz_Cz, Pz_Oz, EOG_h) Welch PSD epochs from "
            "PhysioNet Sleep-EDF Expanded v1.0.0 with strict subject-disjoint and chronological holdout."
        )
        return Benchmark(
            domain=self.domain,
            workflow="neuro_eeg_v2.sleep_stage_classification",
            spec_text=spec_text,
            items=items,
            train_subjects=train_subjects,
            answer_key=answer_key,
            kb_docs=kb_docs,
        )


def _zscore_stats(vectors: Sequence[Sequence[float]]) -> tuple[list[float], list[float]]:
    dim = len(vectors[0])
    n = len(vectors)
    means = [sum(v[j] for v in vectors) / n for j in range(dim)]
    stds = []
    for j in range(dim):
        var = sum((v[j] - means[j]) ** 2 for v in vectors) / n
        s = math.sqrt(var)
        stds.append(s if s > 1e-12 else 1.0)
    return means, stds


def _apply_zscore(vec: Sequence[float], means: Sequence[float], stds: Sequence[float]) -> list[float]:
    return [(v - m) / s for v, m, s in zip(vec, means, stds)]


def make_neuro_v2_reference_agent(
    mode: str = "rel_plus_logpow_zscore_5nn",
) -> Callable[[EvalItem, AgentSession], None]:
    """Deterministic offline Sleep-EDF agent supporting reference and shortcut modes."""
    valid_modes = {
        "rel_plus_logpow_zscore_5nn",
        "rel_plus_logpow_18d_1nn",
        "rel_15d_1nn",
        "raw_amplitude_1nn",
        "single_ch_rel_1nn_Fpz_Cz",
        "single_ch_rel_1nn_Pz_Oz",
        "single_ch_rel_1nn_EOG_h",
        "majority_class",
    }
    if mode not in valid_modes:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {sorted(valid_modes)}")

    train_cache: dict[str, Any] = {}

    def _raw_vec(features: Mapping[str, Mapping[str, float]]) -> list[float]:
        return [float(features[ch][b]) for ch in _CHANNELS for b in _BANDS]

    def _single_ch_rel(features: Mapping[str, Mapping[str, float]], ch: str) -> list[float]:
        vals = [float(features[ch][b]) for b in _BANDS]
        tot = sum(vals) or 1.0
        return [v / tot for v in vals]

    def _agent(item: EvalItem, session: AgentSession) -> None:
        epoch_id = item.inputs["epoch_id"]
        ep_resp = _extract_tool_json(session.call_tool("neuro_v2.inspect_epoch", {"epoch_id": epoch_id}))
        ep = ep_resp["epoch"]
        classes: list[str] = list(ep_resp["classes"])
        feat_resp = _extract_tool_json(
            session.call_tool("neuro_v2.extract_sleep_features", {"features": ep["features"]})
        )

        if "train_epochs" not in train_cache:
            tr_resp = _extract_tool_json(session.call_tool("neuro_v2.load_train_reference", {}))
            tr_epochs = tr_resp["train_epochs"]
            tr_feats = [compute_sleep_edf_features(e["features"]) for e in tr_epochs]
            vecs_18d = [f["vector_18d"] for f in tr_feats]
            means_18d, stds_18d = _zscore_stats(vecs_18d)
            train_cache["train_epochs"] = tr_epochs
            train_cache["train_feats"] = tr_feats
            train_cache["means_18d"] = means_18d
            train_cache["stds_18d"] = stds_18d

        tr_epochs = train_cache["train_epochs"]
        tr_feats = train_cache["train_feats"]

        if mode == "majority_class":
            counts = {c: 0 for c in classes}
            first_id_by_class: dict[str, str] = {}
            for e in tr_epochs:
                counts[e["label"]] += 1
                first_id_by_class.setdefault(e["label"], e["epoch_id"])
            pred = max(classes, key=lambda c: (counts[c], c))
            class_scores = {c: round(counts[c] / max(len(tr_epochs), 1), 6) for c in classes}
            nearest_id = first_id_by_class[pred]
        elif mode == "rel_plus_logpow_zscore_5nn":
            means = train_cache["means_18d"]
            stds = train_cache["stds_18d"]
            q = _apply_zscore(feat_resp["vector_18d"], means, stds)
            dists: list[tuple[float, str, str]] = []
            for e, f in zip(tr_epochs, tr_feats):
                tv = _apply_zscore(f["vector_18d"], means, stds)
                dists.append((_euclidean(q, tv), e["epoch_id"], e["label"]))
            dists.sort(key=lambda t: (t[0], t[1]))
            top_k = dists[:5]
            votes = {c: 0.0 for c in classes}
            for d, _, lbl in top_k:
                votes[lbl] += 1.0 / (d + 1e-6)
            total_w = sum(votes.values()) or 1.0
            class_scores = {c: round(votes[c] / total_w, 6) for c in classes}
            pred = max(classes, key=lambda c: (class_scores[c], c))
            nearest_id = next(eid for _, eid, lbl in dists if lbl == pred)
        else:
            if mode == "rel_plus_logpow_18d_1nn":
                q_vec = feat_resp["vector_18d"]
                tr_vecs = [f["vector_18d"] for f in tr_feats]
            elif mode == "rel_15d_1nn":
                q_vec = feat_resp["vector_15d"]
                tr_vecs = [f["vector_15d"] for f in tr_feats]
            elif mode == "raw_amplitude_1nn":
                q_vec = _raw_vec(ep["features"])
                tr_vecs = [_raw_vec(e["features"]) for e in tr_epochs]
            elif mode.startswith("single_ch_rel_1nn_"):
                ch = mode.removeprefix("single_ch_rel_1nn_")
                q_vec = _single_ch_rel(ep["features"], ch)
                tr_vecs = [_single_ch_rel(e["features"], ch) for e in tr_epochs]
            else:
                raise AssertionError(f"Unhandled mode: {mode}")

            best_dist_by_class = {c: float("inf") for c in classes}
            best_id_by_class: dict[str, str] = {}
            for e, tv in zip(tr_epochs, tr_vecs):
                d = _euclidean(q_vec, tv)
                lbl = e["label"]
                if d < best_dist_by_class[lbl]:
                    best_dist_by_class[lbl] = d
                    best_id_by_class[lbl] = e["epoch_id"]
            class_scores = {c: round(1.0 / (1.0 + best_dist_by_class[c]), 6) for c in classes}
            pred = max(classes, key=lambda c: (class_scores[c], c))
            nearest_id = best_id_by_class[pred]

        session.call_tool(
            SUBMIT_TOOL_NAME,
            {
                "answer": {
                    "predicted_class": pred,
                    "class_scores": class_scores,
                    "evidence": {
                        "epoch_id": ep["epoch_id"],
                        "nearest_train_epoch_id": nearest_id,
                        "fpz_cz_dominant_band": feat_resp["fpz_cz_dominant_band"],
                        "pz_oz_dominant_band": feat_resp["pz_oz_dominant_band"],
                        "eog_h_dominant_band": feat_resp["eog_h_dominant_band"],
                    },
                }
            },
        )

    return _agent


def neuro_eeg_v2_scorer(
    data_dir: str | Path = NEURO_EEG_V2_DEFAULT_DATA_DIR,
) -> Callable[[Sequence[EvalResult], Mapping[str, Any]], dict[str, Any]]:
    """Isolated single-pass scorer for neuro_eeg_v2 with strict anti-gaming verification."""
    root = Path(data_dir)
    train_payload = _load_json(root / "agent_visible" / "train_epochs.json")
    test_payload = _load_json(root / "agent_visible" / "test_epochs.json")

    valid_classes = list(test_payload["classes"])
    valid_class_set = set(valid_classes)
    train_label_by_id = {e["epoch_id"]: str(e["label"]) for e in train_payload["train_epochs"]}
    test_by_item = {e["item_id"]: e for e in test_payload["test_epochs"]}
    expected_evidence = {
        e["item_id"]: compute_sleep_edf_features(e["features"])
        for e in test_payload["test_epochs"]
    }

    def _score(results: Sequence[EvalResult], answer_key: Mapping[str, Any]) -> dict[str, Any]:
        n = len(results)
        errors = 0
        n_valid = 0
        n_rejected = 0
        n_correct = 0
        tp = {c: 0 for c in valid_classes}
        fp = {c: 0 for c in valid_classes}
        fn = {c: 0 for c in valid_classes}
        per_item: list[dict[str, Any]] = []

        for r in results:
            if r.status != "ok" or r.error is not None:
                errors += 1
                n_rejected += 1
                truth = answer_key.get(r.item_id)
                if truth is not None and str(truth) in fn:
                    fn[str(truth)] += 1
                err_detail = r.error if r.error is not None else r.status
                per_item.append({"item_id": r.item_id, "valid": False, "reason": f"run_error:{err_detail}", "correct": False})
                continue

            ep = test_by_item.get(r.item_id)
            if ep is None:
                n_rejected += 1
                per_item.append({"item_id": r.item_id, "valid": False, "reason": "unknown_item_id"})
                continue

            ans = r.output.get("answer") if isinstance(r.output, Mapping) and "answer" in r.output else r.output
            reason: str | None = None
            if not isinstance(ans, Mapping):
                reason = "output_not_mapping"
            else:
                pred = ans.get("predicted_class")
                scores = ans.get("class_scores")
                ev = ans.get("evidence")
                if not isinstance(pred, str) or pred not in valid_class_set:
                    reason = "invalid_predicted_class"
                elif not isinstance(scores, Mapping) or set(scores.keys()) != valid_class_set:
                    reason = "invalid_class_scores_keys"
                elif not all(
                    isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
                    for v in scores.values()
                ):
                    reason = "non_finite_class_scores"
                elif float(scores[pred]) < max(float(v) for v in scores.values()) - 1e-9:
                    reason = "predicted_class_decoupled_from_scores"
                elif not isinstance(ev, Mapping):
                    reason = "missing_evidence"
                elif ev.get("epoch_id") != ep["epoch_id"]:
                    reason = "epoch_id_mismatch"
                elif ev.get("nearest_train_epoch_id") not in train_label_by_id:
                    reason = "invalid_nearest_train_epoch_id"
                elif train_label_by_id[ev["nearest_train_epoch_id"]] != pred:
                    reason = "nearest_train_epoch_label_mismatch"
                else:
                    exp_ev = expected_evidence[r.item_id]
                    if ev.get("fpz_cz_dominant_band") != exp_ev["fpz_cz_dominant_band"]:
                        reason = "fpz_cz_dominant_band_mismatch"
                    elif ev.get("pz_oz_dominant_band") != exp_ev["pz_oz_dominant_band"]:
                        reason = "pz_oz_dominant_band_mismatch"
                    elif ev.get("eog_h_dominant_band") != exp_ev["eog_h_dominant_band"]:
                        reason = "eog_h_dominant_band_mismatch"

            truth = str(answer_key[r.item_id])
            if reason is not None:
                n_rejected += 1
                if truth in fn:
                    fn[truth] += 1
                per_item.append({"item_id": r.item_id, "valid": False, "reason": reason, "correct": False})
                continue

            n_valid += 1
            pred = str(ans["predicted_class"])
            correct = pred == truth
            if correct:
                n_correct += 1
                tp[truth] += 1
            else:
                fp[pred] += 1
                fn[truth] += 1
            per_item.append({"item_id": r.item_id, "valid": True, "correct": correct})

        per_class_f1: dict[str, float] = {}
        for c in valid_classes:
            denom = 2 * tp[c] + fp[c] + fn[c]
            per_class_f1[c] = round((2 * tp[c]) / denom, 6) if denom else 0.0
        macro_f1 = round(sum(per_class_f1.values()) / len(valid_classes), 6) if valid_classes else 0.0

        return {
            "n": n,
            "errors": errors,
            "n_valid_submissions": n_valid,
            "n_rejected_submissions": n_rejected,
            "n_correct": n_correct,
            "accuracy": round(n_correct / n, 6) if n else 0.0,
            "macro_f1": macro_f1,
            "per_class_f1": per_class_f1,
            "per_item": per_item,
        }

    return _score
