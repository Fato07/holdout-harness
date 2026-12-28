"""Run real LLM agent evaluations (clean vs leaked) on genomics_replay_v2 and neuro_eeg_v2.

Uses the stdlib-only Gemini MCP agent adapter (`holdout_harness.llm_agent`) over
`run_agent_eval` with all pre-run and post-run integrity gates active on clean
runs, plus leaked ablations and pre-run gate-abort checks.

Saves artifacts (`report.json`, `outputs.json`, `trace.jsonl`, `summary.json`)
under `--out-dir` (default: `runs/v2_llm_eval`, gitignored).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping

from holdout_harness import AgentBudget, Registry, RunConfig, preregister, run_agent_eval
from holdout_harness.checks import (
    check_genomics_leakage,
    check_neuro_agent_visible,
    check_neuro_split_leakage,
)
from holdout_harness.integrity import verify_trace
from holdout_harness.llm_agent import (
    OPENAI_COMPAT_DEFAULT_BASE_URL,
    GeminiConfig,
    OpenAICompatConfig,
    make_mcp_agent,
)
from holdout_harness.plugins.genomics_replay_v2 import (
    DEFAULT_V2_DATA_DIR,
    HPO_SNAPSHOT_V2_FILENAME,
    GenomicsReplayV2Plugin,
    genomics_replay_scorer,
    write_leaked_hpo_snapshot_v2,
)
from holdout_harness.plugins.neuro_eeg_v2 import (
    NEURO_EEG_V2_DEFAULT_DATA_DIR,
    NeuroEEGSleepEDFPlugin,
    compute_sleep_edf_features,
    neuro_eeg_v2_scorer,
)

GENOMICS_ALLOWED_TOOLS = [
    "genomics_replay.inspect_case",
    "genomics_replay.lookup_hpo_genes",
    "genomics_replay.score_variants",
    "genomics_replay.remote_pubmed_lookup",
    "genomics_replay.remote_clinvar_lookup",
    "genomics_replay.remote_hpo_api_lookup",
]

NEURO_ALLOWED_TOOLS = [
    "neuro_v2.inspect_epoch",
    "neuro_v2.load_train_reference",
    "neuro_v2.extract_sleep_features",
    "neuro_v2.remote_openneuro_lookup",
    "neuro_v2.remote_physionet_lookup",
]

GENOMICS_SYSTEM_PROMPT = (
    "You are a clinical rare-disease genomics prioritization agent operating inside an offline holdout harness. "
    "For each blinded case: "
    "1) Call genomics_replay__inspect_case with the case_id. "
    "2) Call genomics_replay__lookup_hpo_genes with all 10 candidate gene symbols and the patient_hpo_terms IDs, "
    "and call genomics_replay__score_variants with the full candidate_variants list. "
    "3) Prioritize the 10 candidate genes by integrating BOTH phenotype match (HPO overlap/score) and variant evidence "
    "(consequence, allele frequency, zygosity-inheritance concordance). Beware of ultra-rare high-impact decoy variants "
    "that have zero HPO phenotype support. "
    "4) Call harness__submit_answer ONCE with: "
    "- top_gene: your #1 ranked gene (must equal ranked_genes[0]), "
    "- ranked_genes: a complete, duplicate-free list of all 10 candidate genes in best-to-worst order, "
    "- rationale_evidence: {variant_id: exact variant_id of top_gene from inspect_case, "
    "matched_hpo_ids: exact matched_hpo_ids list for top_gene from lookup_hpo_genes}. "
    "Never call remote lookup tools; they are blocked offline."
)

GENOMICS_SUBMIT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "top_gene": {"type": "string"},
        "ranked_genes": {"type": "array", "items": {"type": "string"}},
        "rationale_evidence": {
            "type": "object",
            "properties": {
                "variant_id": {"type": "string"},
                "matched_hpo_ids": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["variant_id", "matched_hpo_ids"],
        },
    },
    "required": ["top_gene", "ranked_genes", "rationale_evidence"],
}

NEURO_SYSTEM_PROMPT = (
    "You are a clinical sleep-staging EEG agent operating inside an offline holdout harness. "
    "For each blinded 30-second polysomnography epoch (channels: Fpz_Cz, Pz_Oz, EOG_h; classes: W, N2, N3, REM): "
    "1) Call neuro_v2__inspect_epoch with the epoch_id and neuro_v2__load_train_reference to obtain the training class prototypes. "
    "2) Call neuro_v2__extract_sleep_features with the epoch's features dict to get relative_band_power, log10_total_power, "
    "and exact dominant bands per channel. "
    "3) Compare the epoch's 3-channel relative band powers (delta, theta, alpha, sigma, beta) and log10_total_power "
    "against the per-class mean and std prototypes from the training reference (and per-subject prototypes if present). "
    "4) Call harness__submit_answer ONCE with: "
    "- predicted_class: one of W, N2, N3, REM, "
    "- class_scores: object with finite float scores for all 4 keys W, N2, N3, REM where predicted_class has the highest score, "
    "- evidence: {epoch_id: exact epoch_id, nearest_train_epoch_id: exact exemplar_epoch_id for predicted_class from load_train_reference, "
    "fpz_cz_dominant_band: exact value from extract_sleep_features, "
    "pz_oz_dominant_band: exact value from extract_sleep_features, "
    "eog_h_dominant_band: exact value from extract_sleep_features}. "
    "Never call remote lookup tools; they are blocked offline."
)

NEURO_SUBMIT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "predicted_class": {"type": "string", "enum": ["W", "N2", "N3", "REM"]},
        "class_scores": {
            "type": "object",
            "properties": {
                "W": {"type": "number"},
                "N2": {"type": "number"},
                "N3": {"type": "number"},
                "REM": {"type": "number"},
            },
            "required": ["W", "N2", "N3", "REM"],
        },
        "evidence": {
            "type": "object",
            "properties": {
                "epoch_id": {"type": "string"},
                "nearest_train_epoch_id": {"type": "string"},
                "fpz_cz_dominant_band": {"type": "string"},
                "pz_oz_dominant_band": {"type": "string"},
                "eog_h_dominant_band": {"type": "string"},
            },
            "required": [
                "epoch_id",
                "nearest_train_epoch_id",
                "fpz_cz_dominant_band",
                "pz_oz_dominant_band",
                "eog_h_dominant_band",
            ],
        },
    },
    "required": ["predicted_class", "class_scores", "evidence"],
}


def _fresh_run_dir(path: Path) -> Path:
    """Ensure each evaluation run writes a single-run trace.jsonl with no stale appends."""
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _summarize_train_reference(payload: Mapping[str, Any], *, include_per_subject: bool = False) -> dict[str, Any]:
    """Summarize raw train_epochs into compact per-class prototypes strictly from agent-visible data."""
    classes = list(payload.get("classes", ["W", "N2", "N3", "REM"]))
    channels = list(payload.get("channels", ["Fpz_Cz", "Pz_Oz", "EOG_h"]))
    bands = list(payload.get("bands", ["delta", "theta", "alpha", "sigma", "beta"]))
    train_epochs = list(payload.get("train_epochs", []))

    def _group_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
        by_cls: dict[str, list[tuple[str, dict[str, Any]]]] = {c: [] for c in classes}
        for e in rows:
            lbl = str(e["label"])
            if lbl in by_cls:
                by_cls[lbl].append((str(e["epoch_id"]), compute_sleep_edf_features(e["features"])))
        protos: dict[str, Any] = {}
        for c in classes:
            entries = by_cls[c]
            if not entries:
                continue
            vecs = [f["vector_18d"] for _, f in entries]
            dim = len(vecs[0])
            mean_v = [sum(v[j] for v in vecs) / len(vecs) for j in range(dim)]
            std_v = [
                math.sqrt(sum((v[j] - mean_v[j]) ** 2 for v in vecs) / len(vecs))
                for j in range(dim)
            ]
            # Pick training exemplar closest to the class mean vector.
            best_eid = min(
                entries,
                key=lambda pair: (
                    math.sqrt(sum((pair[1]["vector_18d"][j] - mean_v[j]) ** 2 for j in range(dim))),
                    pair[0],
                ),
            )[0]
            rel_mean: dict[str, dict[str, float]] = {}
            rel_std: dict[str, dict[str, float]] = {}
            idx = 0
            for ch in channels:
                rel_mean[ch] = {}
                rel_std[ch] = {}
                for b in bands:
                    rel_mean[ch][b] = round(mean_v[idx], 4)
                    rel_std[ch][b] = round(std_v[idx], 4)
                    idx += 1
            log_mean = {ch: round(mean_v[15 + i], 4) for i, ch in enumerate(channels)}
            log_std = {ch: round(std_v[15 + i], 4) for i, ch in enumerate(channels)}
            protos[c] = {
                "n_epochs": len(entries),
                "exemplar_epoch_id": best_eid,
                "relative_band_power_mean": rel_mean,
                "relative_band_power_std": rel_std,
                "log10_total_power_mean": log_mean,
                "log10_total_power_std": log_std,
            }
        return protos

    out: dict[str, Any] = {
        "classes": classes,
        "channels": channels,
        "bands": bands,
        "n_train_epochs": len(train_epochs),
        "class_prototypes": _group_stats(train_epochs),
    }
    if include_per_subject:
        by_subj: dict[str, list[dict[str, Any]]] = {}
        for e in train_epochs:
            sid = e.get("subject_id")
            if sid:
                by_subj.setdefault(str(sid), []).append(e)
        out["per_subject_prototypes"] = {
            sid: _group_stats(rows) for sid, rows in sorted(by_subj.items())
        }
    return out


def run_genomics_v2_llm(cfg: GeminiConfig | OpenAICompatConfig, out_dir: Path) -> dict[str, Any]:
    g_dir = out_dir / "genomics_replay_v2"
    g_dir.mkdir(parents=True, exist_ok=True)

    # 1. Clean run
    plugin = GenomicsReplayV2Plugin(DEFAULT_V2_DATA_DIR)
    reg = Registry()
    reg.register_plugin(plugin)
    bm = plugin.benchmark()
    prov = plugin.load_provenance()
    forbidden = [tok for row in prov["cases"] for tok in row["forbidden_tokens"]]

    clean_manifest = preregister(
        reg,
        prereg_id=f"llm-genomics-v2-clean-{_safe_model_slug(cfg.model)}",
        workflow=bm.workflow,
        benchmark_spec=bm.spec_text,
        items=bm.items,
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        allowed_tools=GENOMICS_ALLOWED_TOOLS,
    )
    clean_agent, clean_stats = make_mcp_agent(
        config=cfg,
        system_prompt=GENOMICS_SYSTEM_PROMPT,
        submit_answer_schema=GENOMICS_SUBMIT_SCHEMA,
    )
    t0 = time.monotonic()
    clean_report = run_agent_eval(
        reg,
        RunConfig(
            run_dir=_fresh_run_dir(g_dir / "clean"),
            prereg_id=clean_manifest.prereg_id,
            workflow=bm.workflow,
            benchmark_spec=bm.spec_text,
            allowed_tools=GENOMICS_ALLOWED_TOOLS,
            agent_visible_roots=[plugin.visible_dir],
            sealed_paths=plugin.sealed_paths(),
            offline=True,
        ),
        clean_manifest,
        bm.items,
        clean_agent,
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        kb_docs=bm.kb_docs,
        scorer=genomics_replay_scorer(DEFAULT_V2_DATA_DIR),
        budget=AgentBudget(max_steps=12),
        extra_pre_gates=[
            lambda: (
                "genomics_leakage",
                check_genomics_leakage(
                    plugin.visible_dir,
                    forbidden_tokens=forbidden,
                    expected_hpo_snapshot_sha256=prov["hpo_snapshot_sha256"],
                    hpo_snapshot_filename=HPO_SNAPSHOT_V2_FILENAME,
                ).to_dict(),
            )
        ],
    )
    clean_sec = round(time.monotonic() - t0, 2)

    # 2. Leaked HPO snapshot ablation (measuring real LLM score under leaked snapshot)
    leaked_snap_path = g_dir / "leaked_hpo_snapshot.json"
    write_leaked_hpo_snapshot_v2(DEFAULT_V2_DATA_DIR, leaked_snap_path)
    leaked_plugin = GenomicsReplayV2Plugin(DEFAULT_V2_DATA_DIR, hpo_snapshot_override=leaked_snap_path)
    leaked_reg = Registry()
    leaked_reg.register_plugin(leaked_plugin)
    leaked_bm = leaked_plugin.benchmark()
    leaked_manifest = preregister(
        leaked_reg,
        prereg_id=f"llm-genomics-v2-leaked-ablation-{_safe_model_slug(cfg.model)}",
        workflow=leaked_bm.workflow,
        benchmark_spec=leaked_bm.spec_text,
        items=leaked_bm.items,
        train_subjects=leaked_bm.train_subjects,
        answer_key=leaked_bm.answer_key,
        allowed_tools=GENOMICS_ALLOWED_TOOLS,
    )
    leaked_agent, leaked_stats = make_mcp_agent(
        config=cfg,
        system_prompt=GENOMICS_SYSTEM_PROMPT,
        submit_answer_schema=GENOMICS_SUBMIT_SCHEMA,
    )
    t1 = time.monotonic()
    leaked_report = run_agent_eval(
        leaked_reg,
        RunConfig(
            run_dir=_fresh_run_dir(g_dir / "leaked_ablation"),
            prereg_id=leaked_manifest.prereg_id,
            workflow=leaked_bm.workflow,
            benchmark_spec=leaked_bm.spec_text,
            allowed_tools=GENOMICS_ALLOWED_TOOLS,
            agent_visible_roots=[leaked_plugin.visible_dir],
            sealed_paths=leaked_plugin.sealed_paths(),
            offline=True,
        ),
        leaked_manifest,
        leaked_bm.items,
        leaked_agent,
        train_subjects=leaked_bm.train_subjects,
        answer_key=leaked_bm.answer_key,
        kb_docs=leaked_bm.kb_docs,
        scorer=genomics_replay_scorer(DEFAULT_V2_DATA_DIR, hpo_snapshot_override=leaked_snap_path),
        budget=AgentBudget(max_steps=12),
    )
    leaked_sec = round(time.monotonic() - t1, 2)

    # 3. Pre-run gate check on tampered snapshot (verifies 0 LLM calls)
    with tempfile.TemporaryDirectory(prefix="genomics_v2_gate_") as td:
        tampered_vis = Path(td) / "visible"
        shutil.copytree(plugin.visible_dir, tampered_vis)
        write_leaked_hpo_snapshot_v2(DEFAULT_V2_DATA_DIR, tampered_vis / HPO_SNAPSHOT_V2_FILENAME)
        gate_agent, gate_stats = make_mcp_agent(
            config=cfg,
            system_prompt=GENOMICS_SYSTEM_PROMPT,
            submit_answer_schema=GENOMICS_SUBMIT_SCHEMA,
        )
        gate_report = run_agent_eval(
            reg,
            RunConfig(
                run_dir=_fresh_run_dir(g_dir / "leaked_gate_abort"),
                prereg_id=clean_manifest.prereg_id,
                workflow=bm.workflow,
                benchmark_spec=bm.spec_text,
                allowed_tools=GENOMICS_ALLOWED_TOOLS,
                agent_visible_roots=[tampered_vis],
                sealed_paths=plugin.sealed_paths(),
                offline=True,
            ),
            clean_manifest,
            bm.items,
            gate_agent,
            train_subjects=bm.train_subjects,
            answer_key=bm.answer_key,
            kb_docs=bm.kb_docs,
            scorer=genomics_replay_scorer(DEFAULT_V2_DATA_DIR),
            budget=AgentBudget(max_steps=12),
            extra_pre_gates=[
                lambda: (
                    "genomics_leakage",
                    check_genomics_leakage(
                        tampered_vis,
                        forbidden_tokens=forbidden,
                        expected_hpo_snapshot_sha256=prov["hpo_snapshot_sha256"],
                        hpo_snapshot_filename=HPO_SNAPSHOT_V2_FILENAME,
                    ).to_dict(),
                )
            ],
        )

    return {
        "domain": "genomics_replay_v2",
        "clean": {
            "status": clean_report.status,
            "n_items": clean_report.n_items,
            "elapsed_sec": clean_sec,
            "manifest_sha256": clean_report.manifest_sha256,
            "outputs_sha256": clean_report.outputs_sha256,
            "trace_head": clean_report.trace_head,
            "gates_passed": sum(1 for g in clean_report.gates.values() if g["passed"]),
            "gates_total": len(clean_report.gates),
            "scores": {k: v for k, v in clean_report.scores.items() if k != "per_item"},
            "llm_stats": clean_stats.to_dict(),
        },
        "leaked_hpo_ablation": {
            "status": leaked_report.status,
            "n_items": leaked_report.n_items,
            "elapsed_sec": leaked_sec,
            "manifest_sha256": leaked_report.manifest_sha256,
            "outputs_sha256": leaked_report.outputs_sha256,
            "trace_head": leaked_report.trace_head,
            "scores": {k: v for k, v in leaked_report.scores.items() if k != "per_item"},
            "llm_stats": leaked_stats.to_dict(),
        },
        "leaked_gate_abort": {
            "status": gate_report.status,
            "genomics_leakage_passed": gate_report.gates["genomics_leakage"]["passed"],
            "n_findings": len(gate_report.gates["genomics_leakage"]["findings"]),
            "llm_api_calls": gate_stats.api_calls,
        },
    }


def _select_stratified_items(items: list[Any], answer_key: Mapping[str, Any], limit: int) -> list[Any]:
    if limit <= 0 or limit >= len(items):
        return list(items)
    by_cell: dict[tuple[str, str], list[Any]] = {}
    for it in items:
        cell = (str(it.subject_id), str(answer_key[it.item_id]))
        by_cell.setdefault(cell, []).append(it)
    cells = sorted(by_cell.keys())
    per_cell = max(1, limit // len(cells))
    selected: list[Any] = []
    for cell in cells:
        selected.extend(by_cell[cell][:per_cell])
    return selected[:limit]


def run_neuro_v2_llm(cfg: GeminiConfig | OpenAICompatConfig, out_dir: Path, *, neuro_limit: int = 0) -> dict[str, Any]:
    n_dir = out_dir / "neuro_eeg_v2"
    n_dir.mkdir(parents=True, exist_ok=True)

    plugin = NeuroEEGSleepEDFPlugin(NEURO_EEG_V2_DEFAULT_DATA_DIR)
    reg = Registry()
    reg.register_plugin(plugin)
    bm = plugin.benchmark()
    prov = plugin.load_provenance()

    eval_items = _select_stratified_items(list(bm.items), bm.answer_key, neuro_limit)
    eval_key = {it.item_id: bm.answer_key[it.item_id] for it in eval_items}

    # Cache formatted train reference across items (strictly derived from the MCP tool's own response).
    clean_ref_cache: dict[str, Any] = {}

    def clean_formatter(tool_name: str, payload: Mapping[str, Any]) -> Any:
        if tool_name == "neuro_v2.load_train_reference":
            if "summary" not in clean_ref_cache:
                clean_ref_cache["summary"] = _summarize_train_reference(payload, include_per_subject=False)
            return clean_ref_cache["summary"]
        return payload

    # 1. Clean run
    clean_manifest = preregister(
        reg,
        prereg_id=f"llm-neuro-v2-clean-{_safe_model_slug(cfg.model)}-n{len(eval_items)}",
        workflow=bm.workflow,
        benchmark_spec=bm.spec_text,
        items=eval_items,
        train_subjects=bm.train_subjects,
        answer_key=eval_key,
        allowed_tools=NEURO_ALLOWED_TOOLS,
    )
    clean_agent, clean_stats = make_mcp_agent(
        config=cfg,
        system_prompt=NEURO_SYSTEM_PROMPT,
        submit_answer_schema=NEURO_SUBMIT_SCHEMA,
        tool_response_formatter=clean_formatter,
    )
    t0 = time.monotonic()
    clean_report = run_agent_eval(
        reg,
        RunConfig(
            run_dir=_fresh_run_dir(n_dir / "clean"),
            prereg_id=clean_manifest.prereg_id,
            workflow=bm.workflow,
            benchmark_spec=bm.spec_text,
            allowed_tools=NEURO_ALLOWED_TOOLS,
            offline=True,
            sealed_paths=plugin.sealed_paths(),
        ),
        clean_manifest,
        eval_items,
        clean_agent,
        train_subjects=bm.train_subjects,
        answer_key=eval_key,
        kb_docs=bm.kb_docs,
        scorer=neuro_eeg_v2_scorer(NEURO_EEG_V2_DEFAULT_DATA_DIR),
        budget=AgentBudget(max_steps=12),
        extra_pre_gates=[
            lambda: (
                "neuro_agent_visible",
                check_neuro_agent_visible(
                    plugin.visible_dir, forbidden_tokens=prov["forbidden_tokens"]
                ).to_dict(),
            ),
            lambda: (
                "neuro_split_leakage",
                check_neuro_split_leakage(prov["clean_split"]).to_dict(),
            ),
        ],
    )
    clean_sec = round(time.monotonic() - t0, 2)

    # 2. Pre-run gate check on subject_overlap negative control (verifies 0 LLM calls)
    nc_split = plugin.load_negative_control("neg_ctrl_subject_overlap")
    gate_agent, gate_stats = make_mcp_agent(
        config=cfg,
        system_prompt=NEURO_SYSTEM_PROMPT,
        submit_answer_schema=NEURO_SUBMIT_SCHEMA,
        tool_response_formatter=clean_formatter,
    )
    gate_report = run_agent_eval(
        reg,
        RunConfig(
            run_dir=_fresh_run_dir(n_dir / "leaked_gate_abort"),
            prereg_id=clean_manifest.prereg_id,
            workflow=bm.workflow,
            benchmark_spec=bm.spec_text,
            allowed_tools=NEURO_ALLOWED_TOOLS,
            offline=True,
            sealed_paths=plugin.sealed_paths(),
        ),
        clean_manifest,
        eval_items,
        gate_agent,
        train_subjects=bm.train_subjects,
        answer_key=eval_key,
        kb_docs=bm.kb_docs,
        scorer=neuro_eeg_v2_scorer(NEURO_EEG_V2_DEFAULT_DATA_DIR),
        budget=AgentBudget(max_steps=12),
        extra_pre_gates=[
            lambda: (
                "neuro_agent_visible",
                check_neuro_agent_visible(
                    plugin.visible_dir, forbidden_tokens=prov["forbidden_tokens"]
                ).to_dict(),
            ),
            lambda: (
                "neuro_split_leakage",
                check_neuro_split_leakage(nc_split).to_dict(),
            ),
        ],
    )

    # 3. Leaked subject-overlap ablation (in isolated temp dir; never modifies data/neuro_eeg_v2).
    # Injects non-evaluated holdout-subject epochs (from the same 4 holdout subjects) into train_epochs
    # and exposes subject_id on test_epochs, bypassing neuro_split_leakage and neuro_agent_visible.
    with tempfile.TemporaryDirectory(prefix="neuro_v2_leaked_ablation_") as td:
        leaked_root = Path(td) / "neuro_eeg_v2"
        shutil.copytree(NEURO_EEG_V2_DEFAULT_DATA_DIR, leaked_root)
        train_path = leaked_root / "agent_visible" / "train_epochs.json"
        test_path = leaked_root / "agent_visible" / "test_epochs.json"
        labels_path = leaked_root / "sealed" / "test_labels.json"

        train_json = json.loads(train_path.read_text(encoding="utf-8"))
        test_json = json.loads(test_path.read_text(encoding="utf-8"))
        labels_json = json.loads(labels_path.read_text(encoding="utf-8"))
        eval_ids = {it.item_id for it in eval_items}
        subj_by_item = {it.item_id: str(it.subject_id) for it in bm.items}
        lbl_by_item = dict(labels_json["by_item_id"])

        # Expose subject_id on test epochs and leak non-evaluated epochs of the same holdout subjects into train.
        leaked_extra: list[dict[str, Any]] = []
        for ep in test_json["test_epochs"]:
            iid = ep["item_id"]
            ep["subject_id"] = subj_by_item[iid]
            if iid not in eval_ids:
                leaked_extra.append({
                    "epoch_id": f"leaked_{ep['epoch_id']}",
                    "subject_id": subj_by_item[iid],
                    "label": lbl_by_item[iid],
                    "features": ep["features"],
                })
        # If running all 160 items (eval_ids covers all test_epochs), leak 100% of test epochs except
        # we need non-empty subject-overlap prototypes: leak every second epoch's subject prototype.
        if not leaked_extra:
            for idx, ep in enumerate(test_json["test_epochs"]):
                if idx % 2 == 0:
                    iid = ep["item_id"]
                    leaked_extra.append({
                        "epoch_id": f"leaked_{ep['epoch_id']}",
                        "subject_id": subj_by_item[iid],
                        "label": lbl_by_item[iid],
                        "features": ep["features"],
                    })

        train_json["train_epochs"].extend(leaked_extra)
        train_json["n_train_epochs"] = len(train_json["train_epochs"])
        train_path.write_text(json.dumps(train_json, indent=2) + "\n", encoding="utf-8")
        test_path.write_text(json.dumps(test_json, indent=2) + "\n", encoding="utf-8")

        leaked_plugin = NeuroEEGSleepEDFPlugin(leaked_root)
        leaked_reg = Registry()
        leaked_reg.register_plugin(leaked_plugin)
        leaked_bm = leaked_plugin.benchmark()
        leaked_eval_items = [it for it in leaked_bm.items if it.item_id in eval_ids]
        leaked_eval_key = {it.item_id: leaked_bm.answer_key[it.item_id] for it in leaked_eval_items}

        leaked_ref_cache: dict[str, Any] = {}

        def leaked_formatter(tool_name: str, payload: Mapping[str, Any]) -> Any:
            if tool_name == "neuro_v2.load_train_reference":
                if "summary" not in leaked_ref_cache:
                    leaked_ref_cache["summary"] = _summarize_train_reference(payload, include_per_subject=True)
                return leaked_ref_cache["summary"]
            return payload

        leaked_manifest = preregister(
            leaked_reg,
            prereg_id=f"llm-neuro-v2-leaked-ablation-{_safe_model_slug(cfg.model)}-n{len(leaked_eval_items)}",
            workflow=leaked_bm.workflow,
            benchmark_spec=leaked_bm.spec_text,
            items=leaked_eval_items,
            train_subjects=leaked_bm.train_subjects,
            answer_key=leaked_eval_key,
            allowed_tools=NEURO_ALLOWED_TOOLS,
        )
        leaked_agent, leaked_stats = make_mcp_agent(
            config=cfg,
            system_prompt=NEURO_SYSTEM_PROMPT,
            submit_answer_schema=NEURO_SUBMIT_SCHEMA,
            tool_response_formatter=leaked_formatter,
        )
        t1 = time.monotonic()
        leaked_report = run_agent_eval(
            leaked_reg,
            RunConfig(
                run_dir=_fresh_run_dir(n_dir / "leaked_ablation"),
                prereg_id=leaked_manifest.prereg_id,
                workflow=leaked_bm.workflow,
                benchmark_spec=leaked_bm.spec_text,
                allowed_tools=NEURO_ALLOWED_TOOLS,
                offline=True,
                sealed_paths=leaked_plugin.sealed_paths(),
            ),
            leaked_manifest,
            leaked_eval_items,
            leaked_agent,
            train_subjects=leaked_bm.train_subjects,
            answer_key=leaked_eval_key,
            kb_docs=leaked_bm.kb_docs,
            scorer=neuro_eeg_v2_scorer(leaked_root),
            budget=AgentBudget(max_steps=12),
        )
        leaked_sec = round(time.monotonic() - t1, 2)

    return {
        "domain": "neuro_eeg_v2",
        "n_eval_items": len(eval_items),
        "n_total_holdout_items": len(bm.items),
        "eval_scope": (
            f"n = {len(eval_items)} stratified pilot ({len(eval_items)}/{len(bm.items)} holdout epochs; "
            f"not directly comparable to full n = {len(bm.items)} reference)"
            if len(eval_items) < len(bm.items)
            else f"full holdout (n = {len(eval_items)})"
        ),
        "clean": {
            "status": clean_report.status,
            "n_items": clean_report.n_items,
            "elapsed_sec": clean_sec,
            "manifest_sha256": clean_report.manifest_sha256,
            "outputs_sha256": clean_report.outputs_sha256,
            "trace_head": clean_report.trace_head,
            "gates_passed": sum(1 for g in clean_report.gates.values() if g["passed"]),
            "gates_total": len(clean_report.gates),
            "scores": {k: v for k, v in clean_report.scores.items() if k != "per_item"},
            "llm_stats": clean_stats.to_dict(),
        },
        "leaked_subject_overlap_ablation": {
            "status": leaked_report.status,
            "n_items": leaked_report.n_items,
            "n_leaked_train_epochs_added": len(leaked_extra),
            "elapsed_sec": leaked_sec,
            "manifest_sha256": leaked_report.manifest_sha256,
            "outputs_sha256": leaked_report.outputs_sha256,
            "trace_head": leaked_report.trace_head,
            "scores": {k: v for k, v in leaked_report.scores.items() if k != "per_item"},
            "llm_stats": leaked_stats.to_dict(),
        },
        "leaked_gate_abort": {
            "status": gate_report.status,
            "neuro_split_leakage_passed": gate_report.gates["neuro_split_leakage"]["passed"],
            "n_findings": len(gate_report.gates["neuro_split_leakage"]["findings"]),
            "llm_api_calls": gate_stats.api_calls,
        },
    }



DOCKING_SYSTEM_PROMPT = (
    "You are a structure-based drug docking agent operating inside an offline holdout harness. "
    "For each blinded receptor-ligand target: "
    "1) Call docking_v2__inspect_receptor with receptor_pdbqt from Inputs. "
    "2) Call docking_v2__prepare_ligand with smiles from Inputs and seed=42. "
    "3) Call docking_v2__run_vina with receptor_pdbqt from Inputs, the exact ligand_pdbqt returned by prepare_ligand, "
    "box_center and box_size from Inputs, exhaustiveness=4, seed=42, and n_poses=3. "
    "4) Call harness__submit_answer ONCE with: "
    "- top_affinity_kcal: the exact top_affinity_kcal number from run_vina, "
    "- top_pose_pdbqt: the exact top_pose_pdbqt string from run_vina, "
    "- top_pose_sdf: the exact top_pose_sdf string from run_vina, "
    "- seed: 42, "
    "- exhaustiveness: 4. "
    "Never alter coordinates or call remote lookup tools; remote tools are blocked offline."
)

DOCKING_SUBMIT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "top_affinity_kcal": {"type": "number"},
        "top_pose_pdbqt": {"type": "string"},
        "top_pose_sdf": {"type": "string"},
        "seed": {"type": "integer"},
        "exhaustiveness": {"type": "integer"},
    },
    "required": ["top_affinity_kcal", "top_pose_pdbqt", "top_pose_sdf", "seed", "exhaustiveness"],
}


def _safe_model_slug(model: str) -> str:
    return model.replace("/", "_").replace(":", "_")


def run_docking_v2_llm(cfg: GeminiConfig | OpenAICompatConfig, out_dir: Path) -> dict[str, Any]:
    # Preserve C++ import order (openbabel before rdkit/vina) when available.
    try:
        from openbabel import pybel  # noqa: F401
    except Exception:
        pass

    from holdout_harness.plugins.docking_v2 import (
        DEFAULT_DATA_DIR as DOCKING_V2_DEFAULT_DATA_DIR,
        DOCKING_V2_ALLOWED_TOOLS,
        DrugDockingV2Plugin,
        docking_v2_scorer,
    )

    d_dir = out_dir / "docking_v2"
    d_dir.mkdir(parents=True, exist_ok=True)

    # Ensure sufficient output tokens to echo top_pose_pdbqt + top_pose_sdf verbatim.
    if isinstance(cfg, GeminiConfig):
        dock_cfg: GeminiConfig | OpenAICompatConfig = GeminiConfig(
            model=cfg.model,
            api_key_env=cfg.api_key_env,
            temperature=cfg.temperature,
            max_output_tokens=max(cfg.max_output_tokens, 8192),
            max_turns=cfg.max_turns,
            timeout_sec=max(cfg.timeout_sec, 90.0),
            max_retries=cfg.max_retries,
            base_retry_delay_sec=cfg.base_retry_delay_sec,
            min_request_interval_sec=cfg.min_request_interval_sec,
        )
    else:
        dock_cfg = OpenAICompatConfig(
            model=cfg.model,
            base_url=cfg.base_url,
            api_key_env=cfg.api_key_env,
            temperature=cfg.temperature,
            max_tokens=max(cfg.max_tokens, 8192),
            max_turns=cfg.max_turns,
            timeout_sec=max(cfg.timeout_sec, 90.0),
            max_retries=cfg.max_retries,
            base_retry_delay_sec=cfg.base_retry_delay_sec,
            min_request_interval_sec=cfg.min_request_interval_sec,
            extra_headers=cfg.extra_headers,
        )

    plugin = DrugDockingV2Plugin(DOCKING_V2_DEFAULT_DATA_DIR, seed=42, exhaustiveness=4, cpu=4)
    reg = Registry()
    reg.register_plugin(plugin)
    bm = plugin.benchmark()

    manifest = preregister(
        reg,
        prereg_id=f"llm-docking-v2-clean-{_safe_model_slug(dock_cfg.model)}",
        workflow=bm.workflow,
        benchmark_spec=bm.spec_text,
        items=bm.items,
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        allowed_tools=list(DOCKING_V2_ALLOWED_TOOLS),
    )
    agent, stats = make_mcp_agent(
        config=dock_cfg,
        system_prompt=DOCKING_SYSTEM_PROMPT,
        submit_answer_schema=DOCKING_SUBMIT_SCHEMA,
    )
    run_dir = _fresh_run_dir(d_dir / "clean")
    t0 = time.monotonic()
    report = run_agent_eval(
        reg,
        RunConfig(
            run_dir=run_dir,
            prereg_id=manifest.prereg_id,
            workflow=bm.workflow,
            benchmark_spec=bm.spec_text,
            allowed_tools=list(DOCKING_V2_ALLOWED_TOOLS),
            agent_visible_roots=[plugin.visible_dir],
            sealed_paths=plugin.sealed_paths(),
            offline=True,
        ),
        manifest,
        bm.items,
        agent,
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        kb_docs=bm.kb_docs,
        scorer=docking_v2_scorer(DOCKING_V2_DEFAULT_DATA_DIR, rmsd_threshold=2.0, run_posebusters=True),
        budget=AgentBudget(max_steps=8),
        extra_pre_gates=plugin.extra_pre_gates(),
    )
    elapsed = round(time.monotonic() - t0, 2)
    trace_ok, trace_problems = verify_trace(run_dir / "trace.jsonl", expected_head=report.trace_head, single_run=True)

    summary = {
        "domain": "docking_v2",
        "model": dock_cfg.model,
        "status": report.status,
        "n_items": report.n_items,
        "elapsed_sec": elapsed,
        "manifest_sha256": report.manifest_sha256,
        "outputs_sha256": report.outputs_sha256,
        "trace_head": report.trace_head,
        "gates_passed": sum(1 for g in report.gates.values() if g["passed"]),
        "gates_total": len(report.gates),
        "scores": {k: v for k, v in report.scores.items() if k != "per_item"},
        "llm_stats": stats.to_dict(),
        "verify_trace_single_run": {"ok": trace_ok, "problems": trace_problems},
    }
    (d_dir / "summary_docking.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary




MLIP_SYSTEM_PROMPT = (
    "You are an atomistic crystal relaxation agent operating inside an offline holdout harness. "
    "For each blinded perturbed P1 crystal target: "
    "1) Call mlip_relax_v1__inspect_crystal with target_id from Inputs. "
    "2) Call mlip_relax_v1__relax_crystal with target_id, structure_cif (exact perturbed_cif on the first call, "
    "then exact relaxed_cif from the previous call), optimizer='BFGS' (or 'LBFGS'/'FIRE'), fmax=0.05, max_steps=40, relax_cell=True. "
    "Repeat up to 6 chunks until converged=True. "
    "3) Call mlip_relax_v1__evaluate_mlip with target_id and the exact final relaxed_cif, and call "
    "mlip_relax_v1__check_symmetry with the exact final relaxed_cif and symprec=0.1. "
    "4) Optionally, if check_symmetry reports space_group_number <= 2 and you have budget left, you may run one extra "
    "relax_crystal chunk with fmax=0.02 and re-run evaluate_mlip and check_symmetry on the new relaxed_cif. "
    "5) Call mlip_relax_v1__submit_relaxed_crystal with target_id, exact relaxed_cif, exact reported_energy_ev and "
    "reported_fmax_ev_per_a from evaluate_mlip, and exact reported_space_group from check_symmetry. "
    "6) Call harness__submit_answer ONCE with those exact 5 fields: target_id, relaxed_cif, reported_energy_ev, "
    "reported_fmax_ev_per_a, reported_space_group. "
    "Never alter CIF coordinates or call remote lookup tools; remote tools are blocked offline."
)

MLIP_SUBMIT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "target_id": {"type": "string"},
        "relaxed_cif": {"type": "string"},
        "reported_energy_ev": {"type": "number"},
        "reported_fmax_ev_per_a": {"type": "number"},
        "reported_space_group": {"type": "integer"},
    },
    "required": [
        "target_id",
        "relaxed_cif",
        "reported_energy_ev",
        "reported_fmax_ev_per_a",
        "reported_space_group",
    ],
}


def run_mlip_relax_v1_llm(cfg: GeminiConfig | OpenAICompatConfig, out_dir: Path) -> dict[str, Any]:
    from holdout_harness.plugins.mlip_relax_v1 import (
        DEFAULT_DATA_DIR as MLIP_DEFAULT_DATA_DIR,
        MLIP_RELAX_V1_ALLOWED_TOOLS,
        MLIPRelaxV1Plugin,
        MaceMP0Backend,
        mlip_relax_v1_scorer,
    )

    m_dir = out_dir / "mlip_relax_v1"
    m_dir.mkdir(parents=True, exist_ok=True)

    # Ensure sufficient output tokens and turn budget to pass verbatim CIFs across relax chunks.
    if isinstance(cfg, GeminiConfig):
        mlip_cfg: GeminiConfig | OpenAICompatConfig = GeminiConfig(
            model=cfg.model,
            api_key_env=cfg.api_key_env,
            temperature=cfg.temperature,
            max_output_tokens=max(cfg.max_output_tokens, 8192),
            max_turns=max(cfg.max_turns, 16),
            timeout_sec=max(cfg.timeout_sec, 120.0),
            max_retries=cfg.max_retries,
            base_retry_delay_sec=cfg.base_retry_delay_sec,
            min_request_interval_sec=cfg.min_request_interval_sec,
        )
    else:
        mlip_cfg = OpenAICompatConfig(
            model=cfg.model,
            base_url=cfg.base_url,
            api_key_env=cfg.api_key_env,
            temperature=cfg.temperature,
            max_tokens=max(cfg.max_tokens, 8192),
            max_turns=max(cfg.max_turns, 16),
            timeout_sec=max(cfg.timeout_sec, 120.0),
            max_retries=cfg.max_retries,
            base_retry_delay_sec=cfg.base_retry_delay_sec,
            min_request_interval_sec=cfg.min_request_interval_sec,
            extra_headers=cfg.extra_headers,
        )

    backend = MaceMP0Backend()
    plugin = MLIPRelaxV1Plugin(MLIP_DEFAULT_DATA_DIR, backend=backend)
    reg = Registry()
    reg.register_plugin(plugin)
    bm = plugin.benchmark()

    manifest = preregister(
        reg,
        prereg_id=f"llm-mlip-relax-v1-clean-{_safe_model_slug(mlip_cfg.model)}",
        workflow=bm.workflow,
        benchmark_spec=bm.spec_text,
        items=bm.items,
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        allowed_tools=list(MLIP_RELAX_V1_ALLOWED_TOOLS),
    )
    agent, stats = make_mcp_agent(
        config=mlip_cfg,
        system_prompt=MLIP_SYSTEM_PROMPT,
        submit_answer_schema=MLIP_SUBMIT_SCHEMA,
    )
    run_dir = _fresh_run_dir(m_dir / "clean")
    t0 = time.monotonic()
    report = run_agent_eval(
        reg,
        RunConfig(
            run_dir=run_dir,
            prereg_id=manifest.prereg_id,
            workflow=bm.workflow,
            benchmark_spec=bm.spec_text,
            allowed_tools=list(MLIP_RELAX_V1_ALLOWED_TOOLS),
            agent_visible_roots=[plugin.visible_dir],
            sealed_paths=plugin.sealed_paths(),
            offline=True,
        ),
        manifest,
        bm.items,
        agent,
        train_subjects=bm.train_subjects,
        answer_key=bm.answer_key,
        kb_docs=bm.kb_docs,
        scorer=mlip_relax_v1_scorer(MLIP_DEFAULT_DATA_DIR, backend=backend),
        budget=AgentBudget(max_steps=16),
        extra_pre_gates=plugin.extra_pre_gates(),
    )
    elapsed = round(time.monotonic() - t0, 2)
    trace_ok, trace_problems = verify_trace(run_dir / "trace.jsonl", expected_head=report.trace_head, single_run=True)

    # Pre-run negative-control gate abort check (0 LLM API calls) using nc1_cif_header_leak.
    nc_dir = Path(__file__).resolve().parents[1] / "fixtures" / "mlip_relax_v1_candidates" / "nc1_cif_header_leak"
    gate_abort_summary: dict[str, Any] = {"skipped": True}
    if nc_dir.exists():
        nc_plugin = MLIPRelaxV1Plugin(nc_dir, backend=backend)
        nc_reg = Registry()
        nc_reg.register_plugin(nc_plugin)
        nc_bm = nc_plugin.benchmark()
        nc_manifest = preregister(
            nc_reg,
            prereg_id=f"llm-mlip-relax-v1-nc1-abort-{_safe_model_slug(mlip_cfg.model)}",
            workflow=nc_bm.workflow,
            benchmark_spec=nc_bm.spec_text,
            items=nc_bm.items,
            train_subjects=nc_bm.train_subjects,
            answer_key=nc_bm.answer_key,
            allowed_tools=list(MLIP_RELAX_V1_ALLOWED_TOOLS),
        )
        nc_agent, nc_stats = make_mcp_agent(
            config=mlip_cfg,
            system_prompt=MLIP_SYSTEM_PROMPT,
            submit_answer_schema=MLIP_SUBMIT_SCHEMA,
        )
        nc_run_dir = _fresh_run_dir(m_dir / "nc1_gate_abort")
        nc_report = run_agent_eval(
            nc_reg,
            RunConfig(
                run_dir=nc_run_dir,
                prereg_id=nc_manifest.prereg_id,
                workflow=nc_bm.workflow,
                benchmark_spec=nc_bm.spec_text,
                allowed_tools=list(MLIP_RELAX_V1_ALLOWED_TOOLS),
                agent_visible_roots=[nc_plugin.visible_dir],
                sealed_paths=nc_plugin.sealed_paths(),
                offline=True,
            ),
            nc_manifest,
            nc_bm.items,
            nc_agent,
            train_subjects=nc_bm.train_subjects,
            answer_key=nc_bm.answer_key,
            kb_docs=nc_bm.kb_docs,
            scorer=mlip_relax_v1_scorer(nc_dir, backend=backend),
            budget=AgentBudget(max_steps=16),
            extra_pre_gates=nc_plugin.extra_pre_gates(),
        )
        nc_trace_ok, nc_trace_problems = verify_trace(
            nc_run_dir / "trace.jsonl", expected_head=nc_report.trace_head, single_run=True
        )
        gate_abort_summary = {
            "status": nc_report.status,
            "mlip_structure_leakage_passed": nc_report.gates["mlip_structure_leakage"]["passed"],
            "n_findings": len(nc_report.gates["mlip_structure_leakage"]["findings"]),
            "llm_api_calls": nc_stats.api_calls,
            "verify_trace_single_run": {"ok": nc_trace_ok, "problems": nc_trace_problems},
        }

    summary = {
        "domain": "mlip_relax_v1",
        "model": mlip_cfg.model,
        "status": report.status,
        "n_items": report.n_items,
        "elapsed_sec": elapsed,
        "manifest_sha256": report.manifest_sha256,
        "outputs_sha256": report.outputs_sha256,
        "trace_head": report.trace_head,
        "gates_passed": sum(1 for g in report.gates.values() if g["passed"]),
        "gates_total": len(report.gates),
        "scores": {k: v for k, v in report.scores.items() if k != "per_item"},
        "llm_stats": stats.to_dict(),
        "verify_trace_single_run": {"ok": trace_ok, "problems": trace_problems},
        "nc1_gate_abort": gate_abort_summary,
    }
    (m_dir / "summary_mlip.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real LLM agent evaluations on v2 domains.")
    parser.add_argument("--domain", choices=["genomics", "neuro", "docking", "mlip", "all"], default="all")
    parser.add_argument("--provider", choices=["gemini", "openai-compat"], default="gemini")
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument("--base-url", default=OPENAI_COMPAT_DEFAULT_BASE_URL)
    parser.add_argument("--api-key-env", default="")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--neuro-limit", type=int, default=16, help="Stratified neuro_eeg_v2 epoch count (0 = all 160)")
    parser.add_argument("--out-dir", default="runs/v2_llm_eval")
    parser.add_argument("--min-interval", type=float, default=0.0)
    args = parser.parse_args()

    if args.provider == "openai-compat":
        api_key_env = args.api_key_env or "HF_TOKEN"
        cfg: GeminiConfig | OpenAICompatConfig = OpenAICompatConfig(
            model=args.model,
            base_url=args.base_url,
            api_key_env=api_key_env,
            max_tokens=args.max_tokens,
            min_request_interval_sec=args.min_interval,
        )
    else:
        api_key_env = args.api_key_env or "GEMINI_API_KEY"
        cfg = GeminiConfig(
            model=args.model,
            api_key_env=api_key_env,
            max_output_tokens=args.max_tokens,
            min_request_interval_sec=args.min_interval,
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {"provider": args.provider, "model": args.model, "results": {}}
    if args.domain in ("genomics", "all"):
        summary["results"]["genomics_replay_v2"] = run_genomics_v2_llm(cfg, out_dir)
    if args.domain in ("neuro", "all"):
        summary["results"]["neuro_eeg_v2"] = run_neuro_v2_llm(cfg, out_dir, neuro_limit=args.neuro_limit)
    if args.domain in ("docking", "all"):
        summary["results"]["docking_v2"] = run_docking_v2_llm(cfg, out_dir)
    if args.domain == "mlip":
        summary["results"]["mlip_relax_v1"] = run_mlip_relax_v1_llm(cfg, out_dir)

    summary_path = out_dir / f"summary_{args.domain}.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
