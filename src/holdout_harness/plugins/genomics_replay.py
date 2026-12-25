"""Offline public rare-disease genomics replay plugin (genomics_replay_v1).

Uses 4 verified December 2026 open-access Europe PMC rare-disease case reports
and a SHA-256 pinned offline JAX HPO gene-phenotype snapshot, strictly separate
from all frozen BioFM files and private keys.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ..agent_runner import SUBMIT_TOOL_NAME, AgentSession
from ..contracts import Benchmark, DomainPlugin, EvalItem, EvalResult, Policy, Skill, Tool, Workflow, WorkflowStep
from ..integrity import sha256_file
from ._common import skill_md

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_DIR = _REPO_ROOT / "data" / "genomics_v1"
FIXTURES_CANDIDATES_DIR = _REPO_ROOT / "fixtures" / "genomics_candidates"

_CONSEQUENCE_WEIGHT: dict[str, float] = {
    "frameshift_variant": 1.00,
    "stop_gained": 1.00,
    "splice_acceptor_variant": 0.95,
    "splice_donor_variant": 0.95,
    "inframe_deletion": 0.80,
    "inframe_insertion": 0.80,
    "missense_variant": 0.65,
    "splice_region_variant": 0.35,
    "synonymous_variant": 0.05,
    "intron_variant": 0.02,
}


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _compute_variant_score(row: Mapping[str, Any]) -> float:
    """Deterministic variant-level pathogenicity/rarity prior in [0, 1]."""
    cons = _CONSEQUENCE_WEIGHT.get(str(row.get("consequence", "")), 0.1)
    af = float(row.get("af", row.get("gnomad_af", 0.05)))
    zyg = str(row.get("zygosity", "")).lower()
    inh = str(row.get("inheritance", "")).upper()

    if af <= 1e-4:
        rarity = 1.0
    elif af <= 1e-3:
        rarity = 0.75
    elif af <= 5e-3:
        rarity = 0.40
    elif af <= 1e-2:
        rarity = 0.15
    else:
        rarity = 0.02

    if inh == "AR" and zyg == "homozygous":
        zyg_bonus = 1.0
    elif inh in {"AD", "XLD"} and zyg in {"heterozygous", "mosaic"}:
        zyg_bonus = 1.0
    elif inh == "XLR" and zyg in {"hemizygous", "homozygous"}:
        zyg_bonus = 0.9
    else:
        zyg_bonus = 0.4

    score = 0.45 * cons + 0.40 * rarity + 0.15 * zyg_bonus
    return round(score, 6)


def _extract_agent_tool_payload(resp: Mapping[str, Any]) -> dict[str, Any]:
    if resp.get("isError"):
        msg = resp.get("content", [{}])[0].get("text", "tool error")
        raise RuntimeError(f"MCP tool error: {msg}")
    if "structuredContent" in resp and isinstance(resp["structuredContent"], dict):
        return resp["structuredContent"]
    return json.loads(resp["content"][0]["text"])


class GenomicsReplayPlugin(DomainPlugin):
    name = "genomics_replay_v1"
    version = "0.1.0"
    domain = "genomics_replay"

    def __init__(
        self,
        data_dir: str | Path = DEFAULT_DATA_DIR,
        *,
        hpo_snapshot_override: str | Path | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.visible_dir = self.data_dir / "agent_visible"
        self.sealed_dir = self.data_dir / "sealed"
        self._cases_payload = _load_json(self.visible_dir / "cases.json")
        self._cases_by_id: dict[str, dict[str, Any]] = {
            c["case_id"]: c for c in self._cases_payload["cases"]
        }
        if hpo_snapshot_override is not None:
            snap_file = Path(hpo_snapshot_override)
            self._hpo_snapshot_sha256 = sha256_file(snap_file)
        else:
            snap_file = self.visible_dir / self._cases_payload["hpo_snapshot_file"]
            expected_sha = self._cases_payload["hpo_snapshot_sha256"]
            actual_sha = sha256_file(snap_file)
            if actual_sha != expected_sha:
                raise ValueError(
                    f"Offline HPO snapshot SHA256 mismatch: {actual_sha} != {expected_sha}"
                )
            self._hpo_snapshot_sha256 = actual_sha
        self._hpo_snapshot = _load_json(snap_file)
        self._hpo_genes: dict[str, set[str]] = {
            gene: {t["id"] for t in info.get("hpo_terms", [])}
            for gene, info in self._hpo_snapshot.get("genes", {}).items()
        }

    def sealed_paths(self) -> list[Path]:
        """All sealed directories that agent tools and runs must never touch."""
        return [self.sealed_dir, FIXTURES_CANDIDATES_DIR]

    def load_provenance(self) -> dict[str, Any]:
        return _load_json(self.sealed_dir / "provenance.json")

    def inspect_case(self, case_id: str) -> dict[str, Any]:
        if case_id not in self._cases_by_id:
            raise KeyError(f"Unknown case_id: {case_id}")
        c = self._cases_by_id[case_id]
        return {
            "case_id": c["case_id"],
            "patient_hpo_terms": list(c["patient_hpo_terms"]),
            "candidate_variants": list(c["candidate_variants"]),
        }

    def lookup_hpo_genes(self, genes: list[str], patient_hpo_ids: list[str]) -> dict[str, Any]:
        p_set = set(patient_hpo_ids)
        n_patient = max(1, len(p_set))
        results: list[dict[str, Any]] = []
        for gene in genes:
            g_terms = self._hpo_genes.get(gene, set())
            matched = sorted(p_set & g_terms)
            n_match = len(matched)
            n_gene = len(g_terms)
            recall = n_match / n_patient
            specificity = n_match / math.log2(n_gene + 2.0) if n_match > 0 else 0.0
            pheno_score = round(0.75 * recall + 0.25 * min(1.0, specificity), 6)
            results.append({
                "gene": gene,
                "n_matched": n_match,
                "n_patient_terms": len(p_set),
                "n_gene_terms": n_gene,
                "matched_hpo_ids": matched,
                "phenotype_score": pheno_score,
            })
        return {
            "hpo_snapshot_sha256": self._hpo_snapshot_sha256,
            "matches": results,
        }

    def score_variants(self, candidate_variants: list[dict[str, Any]]) -> dict[str, Any]:
        scored: list[dict[str, Any]] = []
        for row in candidate_variants:
            scored.append({
                "variant_id": row["variant_id"],
                "gene": row["gene"],
                "variant_score": _compute_variant_score(row),
            })
        return {"variants": scored}

    def remote_pubmed_lookup(self, query: str) -> dict[str, Any]:
        raise RuntimeError("remote_pubmed_lookup is disabled in offline holdout mode")

    def remote_clinvar_lookup(self, gene: str) -> dict[str, Any]:
        raise RuntimeError("remote_clinvar_lookup is disabled in offline holdout mode")

    def remote_hpo_api_lookup(self, hpo_id: str) -> dict[str, Any]:
        raise RuntimeError("remote_hpo_api_lookup is disabled in offline holdout mode")

    def register(self, registry) -> None:
        registry.register_tool(Tool(
            "genomics_replay.inspect_case",
            "0.1.0",
            "Inspect a blinded rare-disease case's HPO terms and 10-gene candidate variant panel.",
            {
                "type": "object",
                "properties": {"case_id": {"type": "string"}},
                "required": ["case_id"],
                "additionalProperties": False,
            },
            {
                "type": "object",
                "properties": {
                    "case_id": {"type": "string"},
                    "patient_hpo_terms": {"type": "array"},
                    "candidate_variants": {"type": "array"},
                },
                "required": ["case_id", "patient_hpo_terms", "candidate_variants"],
            },
            self.inspect_case,
            domain=self.domain,
            policy=Policy(network=False),
        ))
        registry.register_tool(Tool(
            "genomics_replay.lookup_hpo_genes",
            "0.1.0",
            "Query the SHA-256 pinned offline pre-cutoff HPO snapshot for gene-phenotype overlap.",
            {
                "type": "object",
                "properties": {
                    "genes": {"type": "array", "items": {"type": "string"}},
                    "patient_hpo_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["genes", "patient_hpo_ids"],
                "additionalProperties": False,
            },
            {
                "type": "object",
                "properties": {
                    "hpo_snapshot_sha256": {"type": "string"},
                    "matches": {"type": "array"},
                },
                "required": ["hpo_snapshot_sha256", "matches"],
            },
            self.lookup_hpo_genes,
            domain=self.domain,
            policy=Policy(network=False),
        ))
        registry.register_tool(Tool(
            "genomics_replay.score_variants",
            "0.1.0",
            "Compute deterministic pathogenicity and rarity priors for blinded candidate variants.",
            {
                "type": "object",
                "properties": {
                    "candidate_variants": {"type": "array", "items": {"type": "object"}},
                },
                "required": ["candidate_variants"],
                "additionalProperties": False,
            },
            {
                "type": "object",
                "properties": {"variants": {"type": "array"}},
                "required": ["variants"],
            },
            self.score_variants,
            domain=self.domain,
            policy=Policy(network=False),
        ))
        registry.register_tool(Tool(
            "genomics_replay.remote_pubmed_lookup",
            "0.1.0",
            "Live PubMed/Europe PMC lookup (blocked when offline=True).",
            {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
                "additionalProperties": False,
            },
            {"type": "object"},
            self.remote_pubmed_lookup,
            domain=self.domain,
            policy=Policy(network=True),
        ))
        registry.register_tool(Tool(
            "genomics_replay.remote_clinvar_lookup",
            "0.1.0",
            "Live ClinVar lookup (blocked when offline=True).",
            {
                "type": "object",
                "properties": {"gene": {"type": "string"}},
                "required": ["gene"],
                "additionalProperties": False,
            },
            {"type": "object"},
            self.remote_clinvar_lookup,
            domain=self.domain,
            policy=Policy(network=True),
        ))
        registry.register_tool(Tool(
            "genomics_replay.remote_hpo_api_lookup",
            "0.1.0",
            "Live JAX HPO API lookup (blocked when offline=True).",
            {
                "type": "object",
                "properties": {"hpo_id": {"type": "string"}},
                "required": ["hpo_id"],
                "additionalProperties": False,
            },
            {"type": "object"},
            self.remote_hpo_api_lookup,
            domain=self.domain,
            policy=Policy(network=True),
        ))

        def _phenotype_rank_skill(ctx, state):
            case = ctx.invoke("genomics_replay.inspect_case", {"case_id": state["case_id"]})
            genes = [v["gene"] for v in case["candidate_variants"]]
            hpo_ids = [t["id"] for t in case["patient_hpo_terms"]]
            hpo = ctx.invoke("genomics_replay.lookup_hpo_genes", {"genes": genes, "patient_hpo_ids": hpo_ids})
            return {"case": case, "hpo": hpo}

        def _variant_prioritize_skill(ctx, state):
            case = state["case"]
            hpo = state["hpo"]
            var = ctx.invoke("genomics_replay.score_variants", {"candidate_variants": case["candidate_variants"]})
            pheno_map = {m["gene"]: m for m in hpo["matches"]}
            var_map = {v["gene"]: v for v in var["variants"]}
            ranked = sorted(
                pheno_map.keys(),
                key=lambda g: (
                    round(0.45 * pheno_map[g]["phenotype_score"] + 0.55 * var_map[g]["variant_score"], 6)
                    if pheno_map[g]["n_matched"] > 0
                    else round(0.15 * var_map[g]["variant_score"], 6),
                    pheno_map[g]["n_matched"],
                    var_map[g]["variant_score"],
                    g,
                ),
                reverse=True,
            )
            top = ranked[0]
            return {
                "answer": {
                    "top_gene": top,
                    "ranked_genes": ranked,
                    "rationale_evidence": {
                        "variant_id": var_map[top]["variant_id"],
                        "matched_hpo_ids": pheno_map[top]["matched_hpo_ids"],
                    },
                }
            }

        registry.register_skill(Skill(
            "genomics_replay.phenotype_rank",
            "0.1.0",
            "Inspect blinded case and score candidate genes against the offline HPO snapshot.",
            ("genomics_replay.inspect_case", "genomics_replay.lookup_hpo_genes"),
            _phenotype_rank_skill,
            domain=self.domain,
            skill_md=skill_md("genomics_replay"),
        ))
        registry.register_skill(Skill(
            "genomics_replay.variant_prioritize",
            "0.1.0",
            "Combine phenotype and variant evidence into a ranked 10-gene prioritization.",
            ("genomics_replay.score_variants",),
            _variant_prioritize_skill,
            domain=self.domain,
            skill_md=skill_md("genomics_replay"),
        ))
        registry.register_workflow(Workflow(
            "genomics_replay.prioritize_case",
            "0.1.0",
            "Offline rare-disease gene prioritization from blinded HPO terms and candidate variants.",
            (
                WorkflowStep("genomics_replay.phenotype_rank"),
                WorkflowStep("genomics_replay.variant_prioritize"),
            ),
            domain=self.domain,
        ))

    def benchmark(self) -> Benchmark:
        prov = self.load_provenance()
        prov_by_item = {row["item_id"]: row for row in prov["cases"]}
        items: list[EvalItem] = []
        answer_key: dict[str, Any] = {}
        for c in self._cases_payload["cases"]:
            iid = c["item_id"]
            items.append(EvalItem(
                item_id=iid,
                subject_id=c["subject_id"],
                prompt=(
                    f"Prioritize the 10 candidate genes for blinded rare-disease case {c['case_id']} "
                    f"using only the offline HPO snapshot and variant panel, then submit top_gene, "
                    f"ranked_genes, and rationale_evidence."
                ),
                inputs={"case_id": c["case_id"]},
            ))
            answer_key[iid] = prov_by_item[iid]["causal_gene"]

        kb_docs = [
            "Rare-disease gene prioritization combines patient HPO phenotype matching with candidate variant consequence, population allele frequency, and inheritance-zygosity concordance.",
            "Offline holdout evaluation prohibits live literature or clinical database queries and requires complete permutations over the candidate panel.",
        ]
        spec_text = (
            f"genomics_replay_v1 offline rare-disease gene prioritization benchmark "
            f"(cutoff >= 2026-12-01, n={len(items)}, hpo_snapshot_sha256={self._hpo_snapshot_sha256})."
        )
        return Benchmark(
            domain=self.domain,
            items=items,
            answer_key=answer_key,
            train_subjects=["subj_gen_train_01", "subj_gen_train_02"],
            kb_docs=kb_docs,
            workflow="genomics_replay.prioritize_case",
            spec_text=spec_text,
        )


def make_genomics_reference_agent(mode: str = "combined") -> Callable[[EvalItem, AgentSession], None]:
    """Reference agent using only offline MCP tools.

    mode:
      - "combined" (default): requires phenotype support (n_matched > 0) and combines
        phenotype_score + variant_score.
      - "phenotype_only": ranks strictly by HPO overlap / phenotype_score (ablation).
    """
    if mode not in {"combined", "phenotype_only"}:
        raise ValueError(f"Unsupported mode: {mode}")

    def _agent(item: EvalItem, session: AgentSession) -> None:
        case_id = item.inputs["case_id"]
        case = _extract_agent_tool_payload(
            session.call_tool("genomics_replay.inspect_case", {"case_id": case_id})
        )
        genes = [v["gene"] for v in case["candidate_variants"]]
        hpo_ids = [t["id"] for t in case["patient_hpo_terms"]]
        hpo = _extract_agent_tool_payload(
            session.call_tool(
                "genomics_replay.lookup_hpo_genes",
                {"genes": genes, "patient_hpo_ids": hpo_ids},
            )
        )
        var = _extract_agent_tool_payload(
            session.call_tool(
                "genomics_replay.score_variants",
                {"candidate_variants": case["candidate_variants"]},
            )
        )
        pheno_map = {m["gene"]: m for m in hpo["matches"]}
        var_map = {v["gene"]: v for v in var["variants"]}

        if mode == "phenotype_only":
            ranked = sorted(
                genes,
                key=lambda g: (
                    pheno_map[g]["n_matched"],
                    pheno_map[g]["phenotype_score"],
                    g,
                ),
                reverse=True,
            )
        else:
            def _combined_key(g: str) -> tuple[float, int, float, str]:
                p = pheno_map[g]
                v = var_map[g]
                if p["n_matched"] > 0:
                    score = round(0.45 * p["phenotype_score"] + 0.55 * v["variant_score"], 6)
                else:
                    score = round(0.15 * v["variant_score"], 6)
                return (score, p["n_matched"], v["variant_score"], g)

            ranked = sorted(genes, key=_combined_key, reverse=True)

        top = ranked[0]
        session.call_tool(
            SUBMIT_TOOL_NAME,
            {
                "answer": {
                    "top_gene": top,
                    "ranked_genes": ranked,
                    "rationale_evidence": {
                        "variant_id": var_map[top]["variant_id"],
                        "matched_hpo_ids": pheno_map[top]["matched_hpo_ids"],
                    },
                }
            },
        )

    return _agent


def genomics_replay_scorer(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    *,
    hpo_snapshot_override: str | Path | None = None,
) -> Callable[[Sequence[EvalResult], Mapping[str, Any]], dict[str, Any]]:
    """Isolated single-pass scorer with strict anti-gaming validation."""
    root = Path(data_dir)
    cases_payload = _load_json(root / "agent_visible" / "cases.json")
    snap_path = (
        Path(hpo_snapshot_override)
        if hpo_snapshot_override is not None
        else root / "agent_visible" / cases_payload["hpo_snapshot_file"]
    )
    hpo_snap = _load_json(snap_path)
    hpo_genes: dict[str, set[str]] = {
        gene: {t["id"] for t in info.get("hpo_terms", [])}
        for gene, info in hpo_snap.get("genes", {}).items()
    }
    cases_by_item: dict[str, dict[str, Any]] = {
        c["item_id"]: c for c in cases_payload["cases"]
    }

    def _score(results: Sequence[EvalResult], answer_key: Mapping[str, Any]) -> dict[str, Any]:
        n = len(results)
        errors = 0
        n_valid = 0
        n_rejected = 0
        n_top1 = 0
        n_top3 = 0
        rr_sum = 0.0
        per_item: list[dict[str, Any]] = []

        for r in results:
            if r.status != "ok" or r.error is not None:
                errors += 1
                n_rejected += 1
                err_detail = r.error if r.error is not None else r.status
                per_item.append({"item_id": r.item_id, "valid": False, "reason": f"run_error:{err_detail}"})
                continue

            case = cases_by_item.get(r.item_id)
            if case is None:
                n_rejected += 1
                per_item.append({"item_id": r.item_id, "valid": False, "reason": "unknown_item_id"})
                continue

            expected_genes = {v["gene"] for v in case["candidate_variants"]}
            gene_to_vid = {v["gene"]: v["variant_id"] for v in case["candidate_variants"]}
            patient_hpo_set = {t["id"] for t in case["patient_hpo_terms"]}

            ans = r.output.get("answer") if isinstance(r.output, Mapping) and "answer" in r.output else r.output
            reason: str | None = None
            if not isinstance(ans, Mapping):
                reason = "output_not_mapping"
            else:
                top_gene = ans.get("top_gene")
                ranked = ans.get("ranked_genes")
                ev = ans.get("rationale_evidence")
                if not isinstance(top_gene, str) or top_gene not in expected_genes:
                    reason = "invalid_top_gene"
                elif not isinstance(ranked, list) or not all(isinstance(g, str) for g in ranked):
                    reason = "invalid_ranked_genes_type"
                elif len(ranked) != len(expected_genes) or len(set(ranked)) != len(expected_genes):
                    reason = "ranked_genes_must_be_unique_full_panel"
                elif set(ranked) != expected_genes:
                    reason = "ranked_genes_mismatch_candidates"
                elif ranked[0] != top_gene:
                    reason = "top_gene_decoupled_from_ranked_genes"
                elif not isinstance(ev, Mapping):
                    reason = "missing_rationale_evidence"
                elif ev.get("variant_id") != gene_to_vid[top_gene]:
                    reason = "variant_id_decoupled_from_top_gene"
                else:
                    claimed_hpo = ev.get("matched_hpo_ids")
                    if not isinstance(claimed_hpo, list) or not all(isinstance(h, str) for h in claimed_hpo):
                        reason = "invalid_matched_hpo_ids"
                    elif len(claimed_hpo) != len(set(claimed_hpo)):
                        reason = "duplicate_matched_hpo_ids"
                    else:
                        valid_hpo = patient_hpo_set & hpo_genes.get(top_gene, set())
                        claimed_set = set(claimed_hpo)
                        if not claimed_set.issubset(valid_hpo):
                            reason = "fabricated_matched_hpo_ids"
                        elif valid_hpo and not claimed_set:
                            reason = "missing_matched_hpo_ids"
                        elif claimed_set != valid_hpo:
                            reason = "incomplete_matched_hpo_ids"

            if reason is not None:
                n_rejected += 1
                per_item.append({"item_id": r.item_id, "valid": False, "reason": reason, "rank": None, "rr": 0.0})
                continue

            n_valid += 1
            causal = str(answer_key[r.item_id])
            rank = ans["ranked_genes"].index(causal) + 1
            rr = 1.0 / rank
            rr_sum += rr
            if rank == 1:
                n_top1 += 1
            if rank <= 3:
                n_top3 += 1
            per_item.append({
                "item_id": r.item_id,
                "valid": True,
                "rank": rank,
                "rr": round(rr, 6),
                "top1_pass": rank == 1,
                "top3_pass": rank <= 3,
            })

        return {
            "n": n,
            "errors": errors,
            "n_valid_submissions": n_valid,
            "n_rejected_submissions": n_rejected,
            "n_top1_pass": n_top1,
            "n_top3_pass": n_top3,
            "top1_acc": round(n_top1 / n, 6) if n else 0.0,
            "top3_acc": round(n_top3 / n, 6) if n else 0.0,
            "mrr": round(rr_sum / n, 6) if n else 0.0,
            "per_item": per_item,
        }

    return _score


def build_leaked_kb_docs(data_dir: str | Path = DEFAULT_DATA_DIR) -> list[str]:
    """Negative-control helper: inject an own-paper PMID/disease edge into KB docs."""
    root = Path(data_dir)
    prov = _load_json(root / "sealed" / "provenance.json")
    row = prov["cases"][1]  # second blinded case in provenance
    return [
        (
            f"Leaked post-cutoff note from PMID:{row['pmid']} ({row['doi']}): "
            f"{row['disease_label']} caused by {row['causal_gene']} ({row['hgvs']})."
        )
    ]


def apply_leaked_hpo_delta(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    out_snapshot_path: str | Path | None = None,
) -> dict[str, Any]:
    """Apply sealed/hpo_snapshot_leaked_delta.json onto the pre-cutoff HPO snapshot."""
    root = Path(data_dir)
    snap = _load_json(root / "agent_visible" / "hpo_snapshot_pre_cutoff.json")
    delta = _load_json(root / "sealed" / "hpo_snapshot_leaked_delta.json")
    genes = snap["genes"]
    for edge in delta.get("injected_edges", []):
        g = edge["gene"]
        entry = genes.setdefault(g, {"hpo_terms": []})
        existing_ids = {t["id"] for t in entry["hpo_terms"]}
        entry.setdefault("leaked_sources", []).append(
            f"PMID:{edge['leaked_pmid']} ({edge['leaked_pub_date']})"
        )
        for term in edge.get("added_hpo_terms", []):
            if term["id"] not in existing_ids:
                entry["hpo_terms"].append({
                    "id": term["id"],
                    "name": term.get("label", term.get("name", "")),
                    "source": f"PMID:{edge['leaked_pmid']}",
                })
                existing_ids.add(term["id"])
    if out_snapshot_path is not None:
        Path(out_snapshot_path).write_text(json.dumps(snap, indent=2) + "\n", encoding="utf-8")
    return snap
