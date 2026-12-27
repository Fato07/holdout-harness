"""Hashing, the pre-registration manifest, sealed-path boundaries and the
tamper-evident JSONL audit trace.

Canonical JSON and the hash-chain layout follow the team's existing freeze
ledger conventions: sorted keys, no insignificant whitespace, UTF-8, and each
entry carrying prev_entry_sha256 plus its own entry_sha256.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

MANIFEST_SCHEMA = "holdout-eval-prereg-manifest/1.0"
TRACE_SCHEMA = "holdout-eval-trace/1.0"
ZERO_HASH = "0" * 64


class IntegrityError(RuntimeError):
    """Raised when an integrity gate fails. The runner fails closed."""


# -- hashing -----------------------------------------------------------------
def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_json(obj: Any) -> str:
    return sha256_text(canonical_json(obj))


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def hash_id_set(ids: Iterable[str]) -> str:
    """Hash a set of ids (order independent, duplicates collapsed)."""
    return sha256_json(sorted(set(ids)))


# -- pre-registration manifest ------------------------------------------------
@dataclass
class PreRegistrationManifest:
    """SHA-256 lock over everything that must be fixed before a run.

    Sealed material is represented only by hashes (answer key hash, holdout id
    set hash, train id set hash); the manifest never embeds answers or ids.
    """

    prereg_id: str
    benchmark_spec_sha256: str
    workflow_config_sha256: str
    components: list[dict[str, Any]]
    sealed_split: dict[str, Any]
    allowed_tools: list[str] = field(default_factory=list)
    schema_version: str = MANIFEST_SCHEMA

    def body(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "prereg_id": self.prereg_id,
            "benchmark_spec_sha256": self.benchmark_spec_sha256,
            "workflow_config_sha256": self.workflow_config_sha256,
            "components": sorted(self.components, key=lambda c: (c["kind"], c["name"])),
            "sealed_split": dict(self.sealed_split),
            "allowed_tools": sorted(self.allowed_tools),
        }

    @property
    def manifest_sha256(self) -> str:
        return sha256_json(self.body())

    def to_dict(self) -> dict[str, Any]:
        d = self.body()
        d["manifest_sha256"] = self.manifest_sha256
        return d

    def write(self, path: str | Path) -> str:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return self.manifest_sha256

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PreRegistrationManifest":
        m = cls(
            prereg_id=d["prereg_id"],
            benchmark_spec_sha256=d["benchmark_spec_sha256"],
            workflow_config_sha256=d["workflow_config_sha256"],
            components=list(d["components"]),
            sealed_split=dict(d["sealed_split"]),
            allowed_tools=list(d.get("allowed_tools", [])),
            schema_version=d.get("schema_version", MANIFEST_SCHEMA),
        )
        if "manifest_sha256" in d and d["manifest_sha256"] != m.manifest_sha256:
            raise IntegrityError("manifest_sha256 does not match manifest contents")
        return m

    @classmethod
    def load(cls, path: str | Path) -> "PreRegistrationManifest":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def build_manifest(
    *,
    prereg_id: str,
    benchmark_spec: str | bytes,
    workflow_config: Mapping[str, Any],
    components: list[dict[str, Any]],
    holdout_item_ids: Iterable[str],
    holdout_subject_ids: Iterable[str],
    train_subject_ids: Iterable[str],
    answer_key: Mapping[str, Any],
    allowed_tools: Iterable[str],
) -> PreRegistrationManifest:
    spec_bytes = benchmark_spec.encode("utf-8") if isinstance(benchmark_spec, str) else benchmark_spec
    holdout_items = sorted(set(holdout_item_ids))
    return PreRegistrationManifest(
        prereg_id=prereg_id,
        benchmark_spec_sha256=sha256_bytes(spec_bytes),
        workflow_config_sha256=sha256_json(dict(workflow_config)),
        components=list(components),
        sealed_split={
            "holdout_item_ids_sha256": hash_id_set(holdout_items),
            "holdout_subject_ids_sha256": hash_id_set(holdout_subject_ids),
            "train_subject_ids_sha256": hash_id_set(train_subject_ids),
            "answer_key_sha256": sha256_json(dict(answer_key)),
            "n_holdout_items": len(holdout_items),
        },
        allowed_tools=sorted(set(allowed_tools)),
    )


def verify_manifest(
    manifest: PreRegistrationManifest,
    *,
    benchmark_spec: str | bytes,
    workflow_config: Mapping[str, Any],
    components: list[dict[str, Any]],
    holdout_item_ids: Iterable[str],
    holdout_subject_ids: Iterable[str],
    train_subject_ids: Iterable[str],
    answer_key: Mapping[str, Any],
    allowed_tools: Iterable[str],
    expected_manifest_sha256: str | None = None,
) -> list[str]:
    """Recompute every locked hash and return a list of mismatches (empty = ok)."""
    fresh = build_manifest(
        prereg_id=manifest.prereg_id,
        benchmark_spec=benchmark_spec,
        workflow_config=workflow_config,
        components=components,
        holdout_item_ids=holdout_item_ids,
        holdout_subject_ids=holdout_subject_ids,
        train_subject_ids=train_subject_ids,
        answer_key=answer_key,
        allowed_tools=allowed_tools,
    )
    problems: list[str] = []
    a, b = manifest.body(), fresh.body()
    for key in ("benchmark_spec_sha256", "workflow_config_sha256", "allowed_tools"):
        if a[key] != b[key]:
            problems.append(f"{key} mismatch")
    if a["components"] != b["components"]:
        problems.append("component versions or source hashes changed")
    for key in sorted(set(a["sealed_split"]) | set(b["sealed_split"])):
        if a["sealed_split"].get(key) != b["sealed_split"].get(key):
            problems.append(f"sealed_split.{key} mismatch")
    if expected_manifest_sha256 is not None and manifest.manifest_sha256 != expected_manifest_sha256:
        problems.append("manifest_sha256 differs from the recorded lock")
    return problems


# -- sealed path boundary ------------------------------------------------------
def _real(p: str | Path) -> Path:
    return Path(os.path.realpath(os.fspath(p)))


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def check_path_isolation(agent_visible_roots: Iterable[str | Path], sealed_paths: Iterable[str | Path]) -> list[str]:
    """Ensure no agent-visible root can reach a sealed path.

    Fails when a sealed path lies inside an agent-visible root, when an
    agent-visible root lies inside a sealed directory, or when a symlink under
    an agent-visible root resolves into sealed material. Symlinks are resolved
    with realpath before comparison.
    """
    problems: list[str] = []
    sealed = [_real(p) for p in sealed_paths]
    for root in agent_visible_roots:
        rroot = _real(root)
        for s in sealed:
            if _is_within(s, rroot):
                problems.append(f"sealed path {s} is inside agent-visible root {rroot}")
            elif _is_within(rroot, s):
                problems.append(f"agent-visible root {rroot} is inside sealed path {s}")
        rootp = Path(root)
        if rootp.is_dir():
            for dirpath, dirnames, filenames in os.walk(rootp, followlinks=False):
                for name in list(dirnames) + filenames:
                    p = Path(dirpath) / name
                    if p.is_symlink():
                        target = _real(p)
                        for s in sealed:
                            if _is_within(target, s):
                                problems.append(f"symlink {p} resolves into sealed path {s}")
    return sorted(set(problems))


def path_touches_sealed(candidate: str, sealed_paths: Iterable[str | Path], base_dir: str | Path | None = None) -> bool:
    """True if a path-like string resolves to, inside, or above a sealed path."""
    if not candidate or "\x00" in candidate or "\n" in candidate or len(candidate) > 4096:
        return False
    try:
        p = Path(candidate)
        if not p.is_absolute() and base_dir is not None:
            p = Path(base_dir) / p
        rp = _real(p)
    except OSError:
        return False
    for s in sealed_paths:
        rs = _real(s)
        if _is_within(rp, rs) or (rp.exists() and rp.is_dir() and _is_within(rs, rp)):
            return True
    return False


# -- tamper-evident JSONL trace -------------------------------------------------
class AuditTrace:
    """Append-only JSONL log whose entries form a SHA-256 hash chain."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.seq = 0
        self.prev = ZERO_HASH
        if self.path.exists() and self.path.stat().st_size:
            entries = [json.loads(l) for l in self.path.read_text(encoding="utf-8").splitlines() if l.strip()]
            ok, _ = verify_trace(self.path)
            if not ok:
                raise IntegrityError(f"existing trace {self.path} fails verification")
            self.seq = entries[-1]["seq"]
            self.prev = entries[-1]["entry_sha256"]

    def append(self, event: str, **payload: Any) -> dict[str, Any]:
        self.seq += 1
        entry = {
            "schema_version": TRACE_SCHEMA,
            "seq": self.seq,
            "event": event,
            "prev_entry_sha256": self.prev,
            **payload,
        }
        entry["entry_sha256"] = sha256_json(entry)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(canonical_json(entry) + "\n")
        self.prev = entry["entry_sha256"]
        return entry


def verify_trace(
    path: str | Path,
    expected_head: str | None = None,
    single_run: bool = True,
) -> tuple[bool, list[str]]:
    """Verify sequence numbers, chain links and entry hashes of a JSONL trace.

    When single_run=True (default), rejects appended multi-run traces containing
    more than one run_start event even when the hash chain itself is unbroken.
    """
    problems: list[str] = []
    prev = ZERO_HASH
    run_starts = 0
    lines = [l for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    for i, line in enumerate(lines, start=1):
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            problems.append(f"line {i}: not valid JSON")
            break
        if entry.get("seq") != i:
            problems.append(f"line {i}: seq {entry.get('seq')} out of order")
        if entry.get("prev_entry_sha256") != prev:
            problems.append(f"line {i}: broken chain link")
        recorded = entry.get("entry_sha256")
        recomputed = sha256_json({k: v for k, v in entry.items() if k != "entry_sha256"})
        if recorded != recomputed:
            problems.append(f"line {i}: entry hash mismatch (tampered)")
        if entry.get("event") == "run_start":
            run_starts += 1
        prev = recorded
    if single_run and run_starts > 1:
        problems.append(f"multiple runs appended to trace (found {run_starts} run_start events)")
    if expected_head is not None and prev != expected_head:
        problems.append("trace head differs from the recorded head")
    return (not problems), problems
