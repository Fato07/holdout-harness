"""Genomics fixture sanitization and pre-cutoff snapshot integrity check.

Verifies that agent-visible genomics files contain:
  1. no forbidden provenance tokens (PMID, PMCID, DOI, publication date,
     disease label, or raw HGVS strings),
  2. no leaked answer-key JSON field names (causal_gene, answer, ground_truth,
     pmid, pmcid, doi, disease_label, hgvs),
  3. a SHA-256 verified offline HPO snapshot matching the pinned pre-cutoff hash,
     with zero embedded PMID/PMCID/DOI citation strings.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

from ..integrity import sha256_file
from .result import CheckResult

_FORBIDDEN_JSON_KEYS = frozenset({
    "causal_gene",
    "causal_variant",
    "causal_variant_id",
    "ground_truth",
    "answer",
    "answer_key",
    "pmid",
    "pmcid",
    "doi",
    "release_date",
    "pub_date",
    "disease_label",
    "hgvs",
    "hgvs_c",
    "hgvs_p",
    "is_synthetic_decoy",
})

_CITATION_PATTERNS = (
    ("pmid_citation", re.compile(r"\bPMID\s*[:#]?\s*\d{6,9}\b", re.IGNORECASE)),
    ("pmcid_citation", re.compile(r"\bPMC\d{6,9}\b", re.IGNORECASE)),
    ("doi_citation", re.compile(r"\b10\.\d{4,9}/[^\s\"',}]+", re.IGNORECASE)),
)


def _walk_json_keys(obj: Any, path: str = "$") -> list[tuple[str, str]]:
    hits: list[tuple[str, str]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            sub = f"{path}.{k}"
            if str(k).lower() in _FORBIDDEN_JSON_KEYS:
                hits.append((sub, str(k)))
            hits.extend(_walk_json_keys(v, sub))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            hits.extend(_walk_json_keys(v, f"{path}[{i}]"))
    return hits


def check_genomics_leakage(
    agent_visible_dir: str | Path,
    *,
    forbidden_tokens: Iterable[str] = (),
    expected_hpo_snapshot_sha256: str | None = None,
    hpo_snapshot_filename: str = "hpo_snapshot_pre_cutoff.json",
) -> CheckResult:
    """Audit agent-visible genomics files for provenance, key, or snapshot leaks."""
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
                for key_path, key_name in _walk_json_keys(parsed):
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
                    "detail": "agent-visible file contains a blinded provenance token",
                })

        for kind, pat in _CITATION_PATTERNS:
            if pat.search(text):
                findings.append({
                    "kind": kind,
                    "location": rel,
                    "detail": f"agent-visible file contains unstripped citation pattern ({kind})",
                })

    if expected_hpo_snapshot_sha256 is not None:
        snap_path = root / hpo_snapshot_filename
        if not snap_path.exists():
            findings.append({
                "kind": "missing_hpo_snapshot",
                "location": hpo_snapshot_filename,
                "detail": "pinned pre-cutoff HPO snapshot is missing from agent_visible/",
            })
        else:
            actual_sha = sha256_file(snap_path)
            if actual_sha != expected_hpo_snapshot_sha256:
                findings.append({
                    "kind": "hpo_snapshot_hash_mismatch",
                    "location": hpo_snapshot_filename,
                    "detail": f"expected {expected_hpo_snapshot_sha256[:12]}..., got {actual_sha[:12]}...",
                })

    return CheckResult(
        name="genomics_leakage",
        passed=not findings,
        findings=findings,
        stats={
            "files_checked": len(files),
            "forbidden_tokens": len(tokens),
            "snapshot_hash_checked": expected_hpo_snapshot_sha256 is not None,
        },
    )
