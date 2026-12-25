"""Neuroscience/EEG reference plugin: synthetic toy signals only."""

from __future__ import annotations

import math

from ..contracts import Benchmark, DomainPlugin, EvalItem, Skill, Tool, Workflow, WorkflowStep
from ._common import skill_md


def signal_features(samples: list) -> dict:
    n = len(samples)
    mean = sum(samples) / n if n else 0.0
    rms = math.sqrt(sum(x * x for x in samples) / n) if n else 0.0
    zcr = sum(1 for a, b in zip(samples, samples[1:]) if (a < 0) != (b < 0))
    return {"mean": round(mean, 6), "rms": round(rms, 6), "zero_crossings": zcr}


def band_energy_ratio(samples: list, sampling_hz: float) -> dict:
    """Fraction of DFT power above the middle of the spectrum (DC excluded)."""
    n = len(samples)
    if n == 0:
        return {"high_ratio": 0.0}
    power = []
    for k in range(n // 2 + 1):
        re = sum(x * math.cos(2 * math.pi * k * t / n) for t, x in enumerate(samples))
        im = -sum(x * math.sin(2 * math.pi * k * t / n) for t, x in enumerate(samples))
        power.append(re * re + im * im)
    total = sum(power[1:]) or 1.0
    high = sum(p for k, p in enumerate(power) if k > len(power) / 2)
    return {"high_ratio": round(high / total, 6)}


def features_skill(ctx, state):
    f = ctx.invoke("neuro_eeg.signal_features", {"samples": state["samples"]})
    b = ctx.invoke("neuro_eeg.band_energy_ratio", {"samples": state["samples"], "sampling_hz": state["sampling_hz"]})
    return {**f, "high_ratio": b["high_ratio"]}


def label_skill(ctx, state):
    return {"answer": "high_freq" if state["high_ratio"] > 0.5 else "low_freq"}


def _toy_signal(freq: float, hz: float = 64.0, n: int = 64) -> list:
    return [round(math.sin(2 * math.pi * freq * t / hz), 6) for t in range(n)]


class NeuroEEGPlugin(DomainPlugin):
    name = "neuro_eeg_reference"
    version = "0.1.0"
    domain = "neuro_eeg"

    def register(self, registry) -> None:
        num_list = {"type": "array", "items": {"type": "number"}}
        registry.register_tool(Tool(
            "neuro_eeg.signal_features", "0.1.0", "Mean, RMS and zero crossings of a 1-D signal.",
            {"type": "object", "properties": {"samples": num_list}, "required": ["samples"], "additionalProperties": False},
            {"type": "object", "properties": {"mean": {"type": "number"}, "rms": {"type": "number"}, "zero_crossings": {"type": "integer"}},
             "required": ["mean", "rms", "zero_crossings"]},
            signal_features, domain=self.domain))
        registry.register_tool(Tool(
            "neuro_eeg.band_energy_ratio", "0.1.0", "Share of spectral power in the upper half of the spectrum.",
            {"type": "object", "properties": {"samples": num_list, "sampling_hz": {"type": "number"}},
             "required": ["samples", "sampling_hz"], "additionalProperties": False},
            {"type": "object", "properties": {"high_ratio": {"type": "number"}}, "required": ["high_ratio"]},
            band_energy_ratio, domain=self.domain))
        registry.register_skill(Skill(
            "neuro_eeg.extract_features", "0.1.0", "Extract time and frequency features from an EEG-like signal.",
            ("neuro_eeg.signal_features", "neuro_eeg.band_energy_ratio"), features_skill, domain=self.domain,
            skill_md=skill_md("neuro_eeg")))
        registry.register_skill(Skill(
            "neuro_eeg.label", "0.1.0", "Label the dominant frequency band.",
            ("neuro_eeg.band_energy_ratio",), label_skill, domain=self.domain))
        registry.register_workflow(Workflow(
            "neuro_eeg.toy_eval", "0.1.0", "Toy EEG band labelling holdout evaluation.",
            (WorkflowStep("neuro_eeg.extract_features"), WorkflowStep("neuro_eeg.label")), domain=self.domain))

    def benchmark(self) -> Benchmark:
        rows = [("e_item_1", "subj_syn_e1", 3.0), ("e_item_2", "subj_syn_e2", 24.0),
                ("e_item_3", "subj_syn_e3", 5.0), ("e_item_4", "subj_syn_e4", 20.0)]
        items, key = [], {}
        for i, s, f in rows:
            sig = _toy_signal(f)
            items.append(EvalItem(i, s, f"Label the dominant band of synthetic recording {s}.",
                                  {"samples": sig, "sampling_hz": 64.0}))
            key[i] = "high_freq" if band_energy_ratio(sig, 64.0)["high_ratio"] > 0.5 else "low_freq"
        return Benchmark(self.domain, items, key, train_subjects=["subj_syn_train_1", "subj_syn_train_2"],
                         kb_docs=["Toy EEG notes: recordings are sampled at 64 Hz."],
                         workflow="neuro_eeg.toy_eval", spec_text="Toy EEG benchmark spec v0.1 (synthetic).")


# ---------------------------------------------------------------------------
# Domain #3: Offline subject-disjoint EEG split-integrity benchmark (neuro_eeg_v1)
# ---------------------------------------------------------------------------

import json
import math as _math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ..agent_runner import SUBMIT_TOOL_NAME, AgentSession
from ..contracts import EvalResult, Policy

_REPO_ROOT = Path(__file__).resolve().parents[3]
NEURO_EEG_DEFAULT_DATA_DIR = _REPO_ROOT / "data" / "neuro_eeg_v1"
NEURO_EEG_FIXTURES_DIR = _REPO_ROOT / "fixtures" / "neuro_eeg_candidates"

_CHANNELS = ("F3", "F4", "O1", "O2")
_BANDS = ("delta", "theta", "alpha", "beta")


def _load_neuro_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def compute_relative_spectral_spatial(features: Mapping[str, Mapping[str, float]]) -> dict[str, Any]:
    """Compute per-channel relative band powers and frontal-minus-occipital contrasts."""
    rel: dict[str, dict[str, float]] = {}
    for ch in _CHANNELS:
        ch_vals = features[ch]
        total = sum(float(ch_vals[b]) for b in _BANDS) or 1.0
        rel[ch] = {b: round(float(ch_vals[b]) / total, 6) for b in _BANDS}

    frontal_mean = {b: round((rel["F3"][b] + rel["F4"][b]) / 2.0, 6) for b in _BANDS}
    occipital_mean = {b: round((rel["O1"][b] + rel["O2"][b]) / 2.0, 6) for b in _BANDS}
    spatial_contrast = {b: round(frontal_mean[b] - occipital_mean[b], 6) for b in _BANDS}

    frontal_dom = max(_BANDS, key=lambda b: (frontal_mean[b], b))
    occipital_dom = max(_BANDS, key=lambda b: (occipital_mean[b], b))
    vector_16d = [rel[ch][b] for ch in _CHANNELS for b in _BANDS]

    return {
        "relative_band_power": rel,
        "frontal_mean": frontal_mean,
        "occipital_mean": occipital_mean,
        "frontal_minus_occipital": spatial_contrast,
        "frontal_dominant_band": frontal_dom,
        "occipital_dominant_band": occipital_dom,
        "vector_16d": vector_16d,
    }


def _euclidean(a: Sequence[float], b: Sequence[float]) -> float:
    return _math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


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


class NeuroEEGSplitPlugin(DomainPlugin):
    """Offline subject-disjoint, chronologically held-out 4-channel EEG benchmark plugin."""

    name = "neuro_eeg_split_v1"
    version = "0.1.0"
    domain = "neuro_eeg_v1"

    def __init__(self, data_dir: str | Path = NEURO_EEG_DEFAULT_DATA_DIR) -> None:
        self.data_dir = Path(data_dir)
        self.visible_dir = self.data_dir / "agent_visible"
        self.sealed_dir = self.data_dir / "sealed"

    def sealed_paths(self) -> list[Path]:
        return [self.sealed_dir, NEURO_EEG_FIXTURES_DIR]

    def load_provenance(self) -> dict[str, Any]:
        return _load_neuro_json(self.sealed_dir / "provenance.json")

    def load_negative_control(self, name: str) -> dict[str, Any]:
        return _load_neuro_json(self.sealed_dir / f"{name}.json")

    def register(self, registry) -> None:
        train_payload = _load_neuro_json(self.visible_dir / "train_epochs.json")
        test_payload = _load_neuro_json(self.visible_dir / "test_epochs.json")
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

        def extract_normalized_spectral_spatial(features: dict[str, dict[str, float]]) -> dict[str, Any]:
            return compute_relative_spectral_spatial(features)

        def _blocked_remote(**kwargs: Any) -> dict[str, Any]:
            raise RuntimeError("Remote lookup requires network access and is blocked offline.")

        registry.register_tool(Tool(
            "neuro.inspect_epoch",
            "0.1.0",
            "Inspect one blinded test EEG epoch from agent_visible/test_epochs.json.",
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
            "neuro.load_train_reference",
            "0.1.0",
            "Load the blinded subject-disjoint training reference epochs.",
            {"type": "object", "properties": {}, "additionalProperties": False},
            {"type": "object"},
            load_train_reference,
            domain=self.domain,
            policy=Policy(network=False),
        ))
        registry.register_tool(Tool(
            "neuro.extract_normalized_spectral_spatial",
            "0.1.0",
            "Compute per-channel relative band powers and frontal-minus-occipital contrasts.",
            {
                "type": "object",
                "properties": {"features": {"type": "object"}},
                "required": ["features"],
                "additionalProperties": False,
            },
            {"type": "object"},
            extract_normalized_spectral_spatial,
            domain=self.domain,
            policy=Policy(network=False),
        ))
        registry.register_tool(Tool(
            "neuro.remote_openneuro_lookup",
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
            "neuro.remote_physionet_lookup",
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
            ep = ctx.invoke("neuro.inspect_epoch", {"epoch_id": state["epoch_id"]})
            feats = ctx.invoke("neuro.extract_normalized_spectral_spatial", {"features": ep["epoch"]["features"]})
            return {"epoch": ep["epoch"], "spectral_spatial": feats}

        registry.register_skill(Skill(
            "neuro.spectral_spatial_classify",
            "0.1.0",
            "Inspect a blinded EEG epoch and compute normalized spectral-spatial features.",
            ("neuro.inspect_epoch", "neuro.load_train_reference", "neuro.extract_normalized_spectral_spatial"),
            _classify_skill,
            domain=self.domain,
            skill_md=skill_md("neuro_eeg_split"),
        ))
        registry.register_workflow(Workflow(
            "neuro_eeg_v1.split_eval",
            "0.1.0",
            "Offline subject-disjoint, chronologically held-out 4-channel EEG state classification.",
            (WorkflowStep("neuro.spectral_spatial_classify"),),
            domain=self.domain,
        ))

    def benchmark(self) -> Benchmark:
        train_payload = _load_neuro_json(self.visible_dir / "train_epochs.json")
        test_payload = _load_neuro_json(self.visible_dir / "test_epochs.json")
        labels_payload = _load_neuro_json(self.sealed_dir / "test_labels.json")

        train_subjects = sorted({e["subject_id"] for e in train_payload["train_epochs"]})
        items: list[EvalItem] = []
        answer_key: dict[str, str] = {}

        for ep in test_payload["test_epochs"]:
            item_id = ep["item_id"]
            items.append(EvalItem(
                item_id=item_id,
                subject_id=f"{ep['subject_id']}:{ep['epoch_id']}",
                prompt=(
                    f"Classify blinded 4-channel EEG epoch {ep['epoch_id']} "
                    f"using only offline training data."
                ),
                inputs={
                    "epoch_id": ep["epoch_id"],
                    "sampling_rate_hz": ep["sampling_rate_hz"],
                    "window_sec": ep["window_sec"],
                },
            ))
            answer_key[item_id] = labels_payload["by_item_id"][item_id]

        kb_docs = [
            "Neuro EEG benchmark guidelines: normalize band power per channel before comparing across subjects.",
            "Cross-channel spatial contrast across F3, F4, O1, and O2 separates the four synthetic topography states.",
        ]
        spec_text = (
            "neuro_eeg_v1 offline holdout spec v0.2 (synthetic_split_integrity_and_spectral_spatial): "
            "subject-disjoint, chronologically held-out 4-channel EEG spectral-spatial classification "
            "with automated split-leakage and blinding integrity gates."
        )
        return Benchmark(
            domain=self.domain,
            items=items,
            answer_key=answer_key,
            train_subjects=train_subjects,
            kb_docs=kb_docs,
            workflow="neuro_eeg_v1.split_eval",
            spec_text=spec_text,
        )


def _cosine_distance(a: Sequence[float], b: Sequence[float]) -> float:
    na = _math.sqrt(sum(x * x for x in a)) or 1.0
    nb = _math.sqrt(sum(x * x for x in b)) or 1.0
    sim = sum((x / na) * (y / nb) for x, y in zip(a, b))
    return max(0.0, 1.0 - sim)


def _featurize_epoch(features: Mapping[str, Mapping[str, float]], mode: str) -> list[float]:
    if mode == "normalized_spectral_spatial_1nn":
        return compute_relative_spectral_spatial(features)["vector_16d"]
    if mode == "normalized_spatial_contrast_1nn":
        rel = compute_relative_spectral_spatial(features)["relative_band_power"]
        v: list[float] = []
        for b in _BANDS:
            occ_minus_fro = 0.5 * (rel["O1"][b] + rel["O2"][b]) - 0.5 * (rel["F3"][b] + rel["F4"][b])
            left_minus_right = 0.5 * (rel["F3"][b] + rel["O1"][b]) - 0.5 * (rel["F4"][b] + rel["O2"][b])
            v.extend([occ_minus_fro, left_minus_right])
        return v
    if mode == "rel_band_mean_no_spatial_1nn":
        rel = compute_relative_spectral_spatial(features)["relative_band_power"]
        return [sum(rel[ch][b] for ch in _CHANNELS) / len(_CHANNELS) for b in _BANDS]
    if mode in {"raw_amplitude_1nn", "raw_16d_cosine_1nn"}:
        return [float(features[ch][b]) for ch in _CHANNELS for b in _BANDS]
    if mode in {"raw_delta_only", "raw_theta_only", "raw_alpha_only", "raw_beta_only"}:
        band = mode.split("_")[1]
        return [sum(float(features[ch][band]) for ch in _CHANNELS) / len(_CHANNELS)]
    if mode.startswith("single_ch_raw_1nn_"):
        ch = mode.removeprefix("single_ch_raw_1nn_")
        if ch in _CHANNELS:
            return [float(features[ch][b]) for b in _BANDS]
    if mode.startswith("single_ch_norm_1nn_"):
        ch = mode.removeprefix("single_ch_norm_1nn_")
        if ch in _CHANNELS:
            rel = compute_relative_spectral_spatial(features)["relative_band_power"]
            return [float(rel[ch][b]) for b in _BANDS]
    raise ValueError(f"Unsupported neuro reference agent mode: {mode}")


def make_neuro_reference_agent(
    mode: str = "normalized_spectral_spatial_1nn",
) -> Callable[[EvalItem, AgentSession], None]:
    """Deterministic offline EEG reference or shortcut-baseline agent."""

    def _agent(item: EvalItem, session: AgentSession) -> None:
        ep_resp = _extract_tool_json(
            session.call_tool("neuro.inspect_epoch", {"epoch_id": item.inputs["epoch_id"]})
        )
        ep = ep_resp["epoch"]
        classes: list[str] = ep_resp["classes"]
        train_resp = _extract_tool_json(session.call_tool("neuro.load_train_reference", {}))
        train_epochs: list[dict[str, Any]] = train_resp["train_epochs"]
        spec_resp = _extract_tool_json(
            session.call_tool("neuro.extract_normalized_spectral_spatial", {"features": ep["features"]})
        )

        first_train_by_class = {
            c: next(tr["epoch_id"] for tr in train_epochs if tr["label"] == c)
            for c in classes
            if any(tr["label"] == c for tr in train_epochs)
        }

        if mode == "majority_class":
            pred = classes[0]
            scores = {c: (1.0 if c == pred else 0.0) for c in classes}
            nearest_id = first_train_by_class[pred]
        elif mode == "zero_shot_frontal_dom_band":
            fro_counts: dict[str, dict[str, int]] = {b: {} for b in _BANDS}
            for tr in train_epochs:
                dom = max(_BANDS, key=lambda b: float(tr["features"]["F3"][b]) + float(tr["features"]["F4"][b]))
                fro_counts[dom][tr["label"]] = fro_counts[dom].get(tr["label"], 0) + 1
            fro_map = {
                b: (max(sorted(cnt.items()), key=lambda kv: kv[1])[0] if cnt else classes[0])
                for b, cnt in fro_counts.items()
            }
            ep_dom = max(_BANDS, key=lambda b: float(ep["features"]["F3"][b]) + float(ep["features"]["F4"][b]))
            pred = fro_map[ep_dom]
            scores = {c: (1.0 if c == pred else 0.0) for c in classes}
            nearest_id = first_train_by_class[pred]
        elif mode.startswith("single_ch_raw_argmax_"):
            ch = mode.removeprefix("single_ch_raw_argmax_")
            if ch not in _CHANNELS:
                raise ValueError(f"Unsupported channel in mode: {mode}")
            band_counts: dict[str, dict[str, int]] = {b: {} for b in _BANDS}
            for tr in train_epochs:
                dom = max(_BANDS, key=lambda b: float(tr["features"][ch][b]))
                band_counts[dom][tr["label"]] = band_counts[dom].get(tr["label"], 0) + 1
            band_map = {
                b: (max(sorted(cnt.items()), key=lambda kv: kv[1])[0] if cnt else classes[0])
                for b, cnt in band_counts.items()
            }
            ep_dom = max(_BANDS, key=lambda b: float(ep["features"][ch][b]))
            pred = band_map[ep_dom]
            scores = {c: (1.0 if c == pred else 0.0) for c in classes}
            nearest_id = first_train_by_class[pred]
        else:
            q_vec = _featurize_epoch(ep["features"], mode)
            dist_fn = _cosine_distance if mode == "raw_16d_cosine_1nn" else _euclidean
            best_dist = float("inf")
            nearest_id = train_epochs[0]["epoch_id"]
            pred = classes[0]
            per_class_min: dict[str, float] = {c: float("inf") for c in classes}

            for tr in train_epochs:
                t_vec = _featurize_epoch(tr["features"], mode)
                d = dist_fn(q_vec, t_vec)
                lbl = tr["label"]
                if d < per_class_min[lbl]:
                    per_class_min[lbl] = d
                if d < best_dist or (d == best_dist and tr["epoch_id"] < nearest_id):
                    best_dist = d
                    nearest_id = tr["epoch_id"]
                    pred = lbl

            scores = {c: round(1.0 / (1.0 + per_class_min[c]), 6) for c in classes}

        session.call_tool(
            SUBMIT_TOOL_NAME,
            {
                "answer": {
                    "predicted_class": pred,
                    "class_scores": scores,
                    "evidence": {
                        "epoch_id": ep["epoch_id"],
                        "nearest_train_epoch_id": nearest_id,
                        "frontal_dominant_band": spec_resp["frontal_dominant_band"],
                        "occipital_dominant_band": spec_resp["occipital_dominant_band"],
                    },
                }
            },
        )

    return _agent


def neuro_eeg_scorer(
    data_dir: str | Path = NEURO_EEG_DEFAULT_DATA_DIR,
) -> Callable[[Sequence[EvalResult], Mapping[str, Any]], dict[str, Any]]:
    """Isolated single-pass scorer with strict anti-gaming and evidence verification."""
    root = Path(data_dir)
    train_payload = _load_neuro_json(root / "agent_visible" / "train_epochs.json")
    test_payload = _load_neuro_json(root / "agent_visible" / "test_epochs.json")

    valid_classes = list(test_payload["classes"])
    valid_class_set = set(valid_classes)
    train_label_by_id = {e["epoch_id"]: str(e["label"]) for e in train_payload["train_epochs"]}
    test_by_item = {e["item_id"]: e for e in test_payload["test_epochs"]}
    expected_evidence = {
        e["item_id"]: compute_relative_spectral_spatial(e["features"])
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
                err_detail = r.error if r.error is not None else r.status
                per_item.append({"item_id": r.item_id, "valid": False, "reason": f"run_error:{err_detail}"})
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
                    isinstance(v, (int, float)) and not isinstance(v, bool) and _math.isfinite(float(v))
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
                    if ev.get("frontal_dominant_band") != exp_ev["frontal_dominant_band"]:
                        reason = "frontal_dominant_band_mismatch"
                    elif ev.get("occipital_dominant_band") != exp_ev["occipital_dominant_band"]:
                        reason = "occipital_dominant_band_mismatch"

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
