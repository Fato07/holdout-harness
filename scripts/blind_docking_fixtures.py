"""Blind post-cutoff PDB complexes from candidates_manifest.json into data/docking_v1/."""

from __future__ import annotations

from openbabel import pybel  # Must import before rdkit/vina on this Linux build.

import hashlib
import json
import urllib.request
from pathlib import Path
from rdkit import Chem


MANIFEST_PATH = Path("/workspace/holdout_harness/fixtures/docking_candidates/candidates_manifest.json")
OUT_DIR = Path("/workspace/holdout_harness/data/docking_v1")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_blinded_receptor(raw_pdb: Path, chain: str) -> str:
    """Keep only primary-conformer protein ATOM lines for the target chain, zero headers."""
    kept: list[str] = []
    serial = 0
    for line in raw_pdb.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.startswith("ATOM  "):
            continue
        if len(line) < 54:
            continue
        if line[21] != chain:
            continue
        altloc = line[16]
        if altloc not in (" ", "A"):
            continue
        serial += 1
        # Normalize altloc to space and renumber serial cleanly; drop segment IDs/comments beyond col 78
        clean = f"ATOM  {serial:5d}{line[11:16]} {line[17:21]}A{line[22:66]}          {line[76:78] if len(line) >= 78 else '  '}"
        kept.append(clean)
    kept.append("TER")
    kept.append("END")
    return "\n".join(kept) + "\n"


def fetch_ligand_sdf(pdb_id: str, chain: str, ccd: str, resseq: int) -> str:
    url = (
        f"https://models.rcsb.org/v1/{pdb_id.lower()}/ligand?"
        f"auth_asym_id={chain}&auth_seq_id={resseq}&label_comp_id={ccd}&encoding=sdf"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "HoldoutEvalHarness/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8")


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    vis_dir = OUT_DIR / "agent_visible"
    sealed_dir = OUT_DIR / "sealed"
    vis_dir.mkdir(parents=True, exist_ok=True)
    sealed_dir.mkdir(parents=True, exist_ok=True)

    # Clear old generated files in vis_dir and sealed_dir
    for d in (vis_dir, sealed_dir):
        for f in d.iterdir():
            if f.is_file():
                f.unlink()

    visible_targets: list[dict] = []
    sealed_targets: list[dict] = []

    for idx, fx in enumerate(manifest["fixtures"], start=1):
        tid = f"target_{idx:02d}"
        raw_pdb = Path(fx["raw_pdb_path"])
        actual_sha = sha256_file(raw_pdb)
        if actual_sha != fx["raw_pdb_sha256"]:
            raise ValueError(f"SHA256 mismatch for {raw_pdb}: {actual_sha} != {fx['raw_pdb_sha256']}")

        rec_pdb_text = extract_blinded_receptor(raw_pdb, fx["chain"])
        rec_pdb_path = vis_dir / f"{tid}_receptor.pdb"
        rec_pdb_path.write_text(rec_pdb_text, encoding="utf-8")

        ob_rec = pybel.readstring("pdb", rec_pdb_text)
        ob_rec.addh()
        rec_pdbqt_text = ob_rec.write("pdbqt", opt={"r": None, "h": None})
        # Strip any OpenBabel REMARK lines containing paths/names just in case
        rec_pdbqt_clean = "\n".join(
            l for l in rec_pdbqt_text.splitlines() if not l.startswith("REMARK")
        ) + "\n"
        rec_pdbqt_path = vis_dir / f"{tid}_receptor.pdbqt"
        rec_pdbqt_path.write_text(rec_pdbqt_clean, encoding="utf-8")

        # Fetch crystal ligand SDF with authoritative bond orders into sealed/
        sdf_text = fetch_ligand_sdf(fx["pdb_id"], fx["chain"], fx["ligand_ccd"], int(fx["ligand_resseq"]))
        mol = Chem.MolFromMolBlock(sdf_text, removeHs=True)
        if mol is None:
            raise RuntimeError(f"RDKit failed to parse crystal SDF for {fx['pdb_id']} {fx['ligand_ccd']}")
        assert mol.GetNumHeavyAtoms() == int(fx["heavy_atoms"]), (
            f"Heavy atom mismatch for {fx['pdb_id']}: {mol.GetNumHeavyAtoms()} != {fx['heavy_atoms']}"
        )
        canonical_smiles = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)

        crystal_sdf_path = sealed_dir / f"{tid}_crystal.sdf"
        crystal_sdf_path.write_text(sdf_text, encoding="utf-8")

        visible_targets.append({
            "item_id": f"dock_{tid}",
            "subject_id": f"subj_dock_{idx:02d}",
            "target_id": tid,
            "receptor_pdb": rec_pdb_path.name,
            "receptor_pdbqt": rec_pdbqt_path.name,
            "ligand_smiles": canonical_smiles,
            "n_heavy_atoms": mol.GetNumHeavyAtoms(),
            "box_center": [float(x) for x in fx["box_center"]],
            "box_size": [float(x) for x in fx["box_size"]],
        })
        sealed_targets.append({
            "item_id": f"dock_{tid}",
            "subject_id": f"subj_dock_{idx:02d}",
            "target_id": tid,
            "fixture_slot": fx["fixture_slot"],
            "pdb_id": fx["pdb_id"],
            "ligand_comp_id": fx["ligand_ccd"],
            "ligand_resseq": int(fx["ligand_resseq"]),
            "chain": fx["chain"],
            "release_date": fx["release_date"],
            "resolution_angstrom": fx["resolution_angstrom"],
            "raw_pdb_sha256": actual_sha,
            "crystal_sdf": crystal_sdf_path.name,
            "crystal_sdf_sha256": sha256_file(crystal_sdf_path),
            "receptor_pdb_sha256": sha256_file(rec_pdb_path),
            "receptor_pdbqt_sha256": sha256_file(rec_pdbqt_path),
        })
        print(f"Blinded {tid} <- {fx['pdb_id']}/{fx['ligand_ccd']} ({fx['release_date']}), {mol.GetNumHeavyAtoms()} heavy atoms, SMILES={canonical_smiles}")

    (vis_dir / "targets.json").write_text(
        json.dumps({"schema": "holdout_docking_targets_v1", "cutoff_date": "2026-10-01", "cutoff_filter": manifest["cutoff_filter"], "targets": visible_targets}, indent=2) + "\n",
        encoding="utf-8",
    )
    (sealed_dir / "provenance.json").write_text(
        json.dumps({"schema": "holdout_docking_provenance_v1", "cutoff_date": "2026-10-01", "cutoff_filter": manifest["cutoff_filter"], "targets": sealed_targets}, indent=2) + "\n",
        encoding="utf-8",
    )
    print("Wrote blinded fixture pack to", OUT_DIR)


if __name__ == "__main__":
    main()
