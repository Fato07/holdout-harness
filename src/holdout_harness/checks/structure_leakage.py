"""Structural biology file sanitization and reference-leakage check.

Verifies that agent-visible PDB, PDBQT, SDF, and JSON files contain:
  1. no identifying PDB metadata records (HEADER, TITLE, COMPND, SOURCE,
     AUTHOR, REMARK, DBREF, JRNL, KEYWDS, HETNAM),
  2. no forbidden PDB accession IDs or ligand CCD codes,
  3. no exact crystal-ligand coordinate triples copied from sealed SDF files.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable, Sequence

from .result import CheckResult

_FORBIDDEN_PDB_PREFIXES = (
    "HEADER",
    "TITLE ",
    "COMPND",
    "SOURCE",
    "KEYWDS",
    "AUTHOR",
    "REMARK",
    "DBREF ",
    "JRNL  ",
    "HETNAM",
)

_SDF_COORD_RE = re.compile(r"^\s*(-?\d+\.\d{4})\s+(-?\d+\.\d{4})\s+(-?\d+\.\d{4})\s+[A-Za-z]{1,2}\s")


def _extract_sdf_coords(sdf_path: Path) -> set[tuple[str, str, str]]:
    coords: set[tuple[str, str, str]] = set()
    if not sdf_path.exists():
        return coords
    for line in sdf_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = _SDF_COORD_RE.match(line)
        if m:
            coords.add((f"{float(m.group(1)):.3f}", f"{float(m.group(2)):.3f}", f"{float(m.group(3)):.3f}"))
    return coords


def check_structure_leakage(
    agent_visible_dir: str | Path,
    *,
    forbidden_tokens: Iterable[str] = (),
    sealed_sdf_paths: Sequence[str | Path] = (),
) -> CheckResult:
    """Audit agent-visible structural files for header, ID, or coordinate leaks."""
    root = Path(agent_visible_dir)
    findings: list[dict[str, Any]] = []
    tokens = [t.strip() for t in forbidden_tokens if t and len(t.strip()) >= 3]
    sealed_coords: set[tuple[str, str, str]] = set()
    for sp in sealed_sdf_paths:
        sealed_coords.update(_extract_sdf_coords(Path(sp)))

    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".pdb", ".pdbqt", ".sdf", ".json"})
    for fpath in files:
        rel = str(fpath.relative_to(root))
        text = fpath.read_text(encoding="utf-8", errors="ignore")
        lines = text.splitlines()

        if fpath.suffix.lower() in {".pdb", ".pdbqt"}:
            for idx, ln in enumerate(lines, 1):
                if any(ln.startswith(pref) for pref in _FORBIDDEN_PDB_PREFIXES):
                    findings.append({
                        "kind": "forbidden_structure_header",
                        "location": f"{rel}:{idx}",
                        "detail": f"unstripped record prefix '{ln[:6].strip()}'",
                    })
                    break

        for tok in tokens:
            if re.search(rf"(?<![A-Za-z0-9]){re.escape(tok)}(?![A-Za-z0-9])", text, flags=re.IGNORECASE):
                findings.append({
                    "kind": "forbidden_identifier_in_structure",
                    "location": rel,
                    "detail": "agent-visible file contains a blinded PDB or ligand identifier",
                })

        if sealed_coords and fpath.suffix.lower() in {".pdb", ".pdbqt", ".sdf"}:
            coord_hits = 0
            for ln in lines:
                if ln.startswith(("ATOM  ", "HETATM")) and len(ln) >= 54:
                    try:
                        triple = (
                            f"{float(ln[30:38]):.3f}",
                            f"{float(ln[38:46]):.3f}",
                            f"{float(ln[46:54]):.3f}",
                        )
                        if triple in sealed_coords:
                            coord_hits += 1
                    except ValueError:
                        pass
            if coord_hits >= 3:
                findings.append({
                    "kind": "sealed_ligand_coordinates_leaked",
                    "location": rel,
                    "detail": f"{coord_hits} atom coordinates match a sealed crystal ligand",
                })

    return CheckResult(
        name="structure_leakage",
        passed=not findings,
        findings=findings,
        stats={"files_checked": len(files), "forbidden_tokens": len(tokens), "sealed_coords": len(sealed_coords)},
    )
