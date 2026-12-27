#!/usr/bin/env python3
"""Reproducible staging, SE(3) blinding, and verification script for docking_v2.

Downloads 8 post-2026-12-01 RCSB PDB X-ray protein-ligand complexes (CC0 1.0 Public Domain),
extracts cofactor-free monomeric receptor chains and non-covalent crystal ligands from mmCIF,
applies a deterministic per-target rigid SE(3) coordinate transform to both receptor and sealed
crystal ligand, computes a jittered search box (1.8 A shift off the crystal centroid), and
writes:
  - fixtures/docking_v2_raw/          (gitignored raw mmCIF cache + SHA-256)
  - fixtures/docking_v2_candidates/   (gitignored unblinded manifest + 4 negative controls)
  - data/docking_v2/agent_visible/    (blinded receptors + targets.json, zero IDs/headers)
  - data/docking_v2/sealed/           (gitignored provenance.json + crystal SDFs)

Requires /workspace/holdout_harness/.venv-docking (openbabel, rdkit, vina, posebusters, numpy).
"""

from __future__ import annotations

from openbabel import pybel  # noqa: E402  # must import before rdkit/vina

import hashlib
import json
import math
import shlex
import shutil
import sys
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from posebusters import PoseBusters
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolAlign
from vina import Vina

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from holdout_harness.checks.structure_leakage import check_structure_leakage  # noqa: E402

CUTOFF_DATE = "2026-12-01"
V1_PDB_IDS = {"45NZ", "9OHA", "9TJZ"}
BOX_JITTER_ANGSTROM = 1.8

STD_AA = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
}

COHORT = [
    {
        "slot": "target_01",
        "pdb_id": "37OH",
        "ligand_ccd": "OJC",
        "uniprot_id": "A0A0A0YVI6",
        "release_date": "2026-12-23",
        "resolution_angstrom": 1.11,
        "target_family": "Ryanodine receptor Ryr domain",
        "se3_seed": 2026122501,
        "jitter_seed": 9026122501,
    },
    {
        "slot": "target_02",
        "pdb_id": "29LG",
        "ligand_ccd": "JH1",
        "uniprot_id": "Q9Z2X8",
        "release_date": "2026-12-16",
        "resolution_angstrom": 1.14,
        "target_family": "Kelch-like ECH-associated protein 1 (Keap1)",
        "se3_seed": 2026122502,
        "jitter_seed": 9026122502,
    },
    {
        "slot": "target_03",
        "pdb_id": "36EN",
        "ligand_ccd": "A1DNM",
        "uniprot_id": "P01116",
        "release_date": "2026-12-16",
        "resolution_angstrom": 1.43,
        "target_family": "GTPase KRas isoform 2B",
        "se3_seed": 2026122503,
        "jitter_seed": 9026122503,
    },
    {
        "slot": "target_04",
        "pdb_id": "21EW",
        "ligand_ccd": "A1MC4",
        "uniprot_id": "P07901",
        "release_date": "2026-12-16",
        "resolution_angstrom": 1.49,
        "target_family": "Heat shock protein HSP 90-alpha",
        "se3_seed": 2026122504,
        "jitter_seed": 9026122504,
    },
    {
        "slot": "target_05",
        "pdb_id": "41AW",
        "ligand_ccd": "7YY",
        "uniprot_id": "P0DTD1",
        "release_date": "2026-12-23",
        "resolution_angstrom": 1.50,
        "target_family": "3C-like proteinase nsp5",
        "se3_seed": 2026122505,
        "jitter_seed": 9026122505,
    },
    {
        "slot": "target_06",
        "pdb_id": "9O0Z",
        "ligand_ccd": "A1B7Z",
        "uniprot_id": "P28347",
        "release_date": "2026-12-16",
        "resolution_angstrom": 1.53,
        "target_family": "Transcriptional enhancer factor TEF-1 (TEAD1)",
        "se3_seed": 2026122506,
        "jitter_seed": 9026122506,
    },
    {
        "slot": "target_07",
        "pdb_id": "34EE",
        "ligand_ccd": "A1KP5",
        "uniprot_id": "P10721",
        "release_date": "2026-12-23",
        "resolution_angstrom": 1.90,
        "target_family": "Mast/stem cell growth factor receptor Kit",
        "se3_seed": 2026122507,
        "jitter_seed": 9026122507,
    },
    {
        "slot": "target_08",
        "pdb_id": "9ZL6",
        "ligand_ccd": "A1A74",
        "uniprot_id": "P37231",
        "release_date": "2026-12-16",
        "resolution_angstrom": 1.99,
        "target_family": "Peroxisome proliferator-activated receptor gamma",
        "se3_seed": 2026122508,
        "jitter_seed": 9026122508,
    },
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_cif_atoms(cif_path: Path) -> list[dict[str, str]]:
    lines = cif_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    cols: list[str] = []
    rows: list[dict[str, str]] = []
    in_atom = False
    for ln in lines:
        s = ln.strip()
        if s == "loop_":
            cols, in_atom = [], False
            continue
        if s.startswith("_atom_site."):
            cols.append(s.split(".", 1)[1])
            in_atom = True
            continue
        if in_atom:
            if not s or s.startswith("#") or s.startswith("_") or s == "loop_":
                if rows:
                    break
                continue
            parts = shlex.split(s)
            if len(parts) == len(cols):
                rows.append(dict(zip(cols, parts)))
    return rows


def fetch_ccd_smiles(ccd: str, cache_dir: Path) -> str:
    cache_file = cache_dir / f"ccd_{ccd}.json"
    if cache_file.exists():
        cc_data = json.loads(cache_file.read_text(encoding="utf-8"))
    else:
        url = f"https://data.rcsb.org/rest/v1/core/chemcomp/{ccd}"
        with urllib.request.urlopen(url, timeout=20) as r:
            cc_data = json.loads(r.read().decode("utf-8"))
        cache_file.write_text(json.dumps(cc_data, indent=2) + "\n", encoding="utf-8")
    for d in cc_data.get("pdbx_chem_comp_descriptor", []):
        if d.get("type") == "SMILES_CANONICAL" and d.get("program") == "OpenEye OEToolkits":
            return str(d["descriptor"])
    desc = cc_data.get("rcsb_chem_comp_descriptor") or {}
    return str(desc.get("smilesstereo") or desc.get("smiles") or "")


def deterministic_se3(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    M = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(M)
    Q = Q @ np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    t = rng.uniform(-50.0, 50.0, size=3)
    return Q, t


def write_clean_pdb(atoms: list[dict[str, str]], out_path: Path, Q: np.ndarray, t: np.ndarray, rec_type: str = "ATOM") -> None:
    out: list[str] = []
    for idx, a in enumerate(atoms, 1):
        xyz = Q @ np.array([float(a["Cartn_x"]), float(a["Cartn_y"]), float(a["Cartn_z"])]) + t
        aname = a["label_atom_id"]
        aname = f" {aname:<3s}" if len(aname) < 4 else aname[:4]
        resn = a["label_comp_id"][:3] if rec_type == "ATOM" else "LIG"
        resseq = int(a["auth_seq_id"]) if a["auth_seq_id"].lstrip("-").isdigit() else 1
        elem = a["type_symbol"].upper()[:2]
        out.append(
            f"{rec_type:<6s}{idx:5d} {aname:4s} {resn:>3s} A{resseq:4d}    "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00 20.00          {elem:>2s}  "
        )
    out.append("END")
    out_path.write_text("\n".join(out) + "\n", encoding="utf-8")


def main() -> None:
    raw_dir = REPO_ROOT / "fixtures" / "docking_v2_raw"
    cand_dir = REPO_ROOT / "fixtures" / "docking_v2_candidates"
    vis_dir = REPO_ROOT / "data" / "docking_v2" / "agent_visible"
    sealed_dir = REPO_ROOT / "data" / "docking_v2" / "sealed"
    for d in (raw_dir, cand_dir, vis_dir, sealed_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Disjointness assertions
    pdb_ids = [c["pdb_id"] for c in COHORT]
    uniprots = [c["uniprot_id"] for c in COHORT]
    assert len(set(pdb_ids)) == len(COHORT), "duplicate PDB IDs"
    assert len(set(uniprots)) == len(COHORT), "duplicate UniProt IDs"
    assert set(pdb_ids).isdisjoint(V1_PDB_IDS), "overlap with docking_v1"

    visible_targets: list[dict[str, Any]] = []
    sealed_provenance: list[dict[str, Any]] = []
    candidate_records: list[dict[str, Any]] = []
    pb = PoseBusters(config="dock")

    for idx, spec in enumerate(COHORT, 1):
        pdb_id = spec["pdb_id"]
        ccd = spec["ligand_ccd"]
        slot = spec["slot"]
        cif_path = raw_dir / f"{pdb_id}.cif"
        if not cif_path.exists():
            tmp_cif = Path("/tmp/docking_v2_screen") / f"{pdb_id}.cif"
            if tmp_cif.exists():
                shutil.copy2(tmp_cif, cif_path)
            else:
                urllib.request.urlretrieve(f"https://files.rcsb.org/download/{pdb_id}.cif", cif_path)

        raw_sha = sha256_file(cif_path)
        text = cif_path.read_text(encoding="utf-8", errors="ignore")
        assert not any("covale" in ln and ccd in ln for ln in text.splitlines()), f"{pdb_id} has covalent link"

        rows = parse_cif_atoms(cif_path)
        lig_groups: dict[tuple[str, str], list[dict[str, str]]] = {}
        for r in rows:
            if r.get("group_PDB") == "HETATM" and r.get("label_comp_id") == ccd and r.get("type_symbol", "").upper() != "H":
                lig_groups.setdefault((r.get("auth_asym_id", "A"), r.get("auth_seq_id", "1")), []).append(r)

        chosen = None
        for key, lrows in sorted(lig_groups.items()):
            if {r.get("label_alt_id", ".") for r in lrows}.issubset({".", "?"}):
                chosen = (key, lrows)
                break
        assert chosen is not None, f"{pdb_id}: no clean altloc-free ligand instance"
        (chain, resseq), lrows = chosen

        # Verify monomeric pocket (0 other-chain contacts within 4.5 A)
        lpts_raw = np.array([[float(r["Cartn_x"]), float(r["Cartn_y"]), float(r["Cartn_z"])] for r in lrows])
        other_ch_contacts = 0
        for r in rows:
            if r.get("group_PDB") == "ATOM" and r.get("label_comp_id") in STD_AA and r.get("type_symbol", "").upper() != "H":
                if r.get("auth_asym_id") != chain:
                    p = np.array([float(r["Cartn_x"]), float(r["Cartn_y"]), float(r["Cartn_z"])])
                    if float(np.linalg.norm(lpts_raw - p, axis=1).min()) < 4.5:
                        other_ch_contacts += 1
        assert other_ch_contacts == 0, f"{pdb_id} has {other_ch_contacts} other-chain pocket contacts"

        prows = [
            r for r in rows
            if r.get("group_PDB") == "ATOM"
            and r.get("auth_asym_id") == chain
            and r.get("label_comp_id") in STD_AA
            and r.get("type_symbol", "").upper() != "H"
            and r.get("label_alt_id", ".") in {".", "?", "A"}
        ]
        raw_rec_coords = {(f"{float(r['Cartn_x']):.3f}", f"{float(r['Cartn_y']):.3f}", f"{float(r['Cartn_z']):.3f}") for r in prows}

        smiles_raw = fetch_ccd_smiles(ccd, raw_dir)
        tmpl = Chem.MolFromSmiles(smiles_raw)
        assert tmpl is not None and tmpl.GetNumHeavyAtoms() == len(lrows), f"{pdb_id} HA mismatch"
        can_smiles = Chem.MolToSmiles(tmpl, isomericSmiles=True, canonical=True)

        # Deterministic per-target rigid SE(3) transform
        Q, t = deterministic_se3(spec["se3_seed"])
        rec_pdb_name = f"{slot}_receptor.pdb"
        rec_pdbqt_name = f"{slot}_receptor.pdbqt"
        crys_sdf_name = f"{slot}_crystal.sdf"

        rec_pdb_path = vis_dir / rec_pdb_name
        rec_pdbqt_path = vis_dir / rec_pdbqt_name
        crys_sdf_path = sealed_dir / crys_sdf_name
        tmp_lig_pdb = cand_dir / f"{slot}_tmp_lig.pdb"

        write_clean_pdb(prows, rec_pdb_path, Q, t, "ATOM")
        write_clean_pdb(lrows, tmp_lig_pdb, Q, t, "HETATM")

        # Verify 0 raw coordinate overlap after SE(3) transform
        vis_rec_coords = set()
        for ln in rec_pdb_path.read_text(encoding="utf-8").splitlines():
            if ln.startswith("ATOM  "):
                vis_rec_coords.add((f"{float(ln[30:38]):.3f}", f"{float(ln[38:46]):.3f}", f"{float(ln[46:54]):.3f}"))
        assert len(vis_rec_coords & raw_rec_coords) == 0, f"{pdb_id}: raw coordinate leaked after SE(3)"

        # Convert receptor to clean PDBQT (strip all OpenBabel REMARK/TITLE lines)
        ob_rec = next(pybel.readfile("pdb", str(rec_pdb_path)))
        ob_rec.addh()
        pdbqt_lines = [ln for ln in ob_rec.write("pdbqt").splitlines() if ln.startswith(("ATOM", "TER"))]
        rec_pdbqt_path.write_text("\n".join(pdbqt_lines) + "\n", encoding="utf-8")

        # Build sanitized crystal SDF with template bond orders
        ob_lig = next(pybel.readfile("pdb", str(tmp_lig_pdb)))
        rd_lig = Chem.MolFromMolBlock(ob_lig.write("sdf"), sanitize=False, removeHs=True)
        rd_lig_bo = AllChem.AssignBondOrdersFromTemplate(tmpl, rd_lig)
        Chem.SanitizeMol(rd_lig_bo)
        rd_lig_bo.SetProp("_Name", f"{slot}_crystal")
        w = Chem.SDWriter(str(crys_sdf_path))
        w.write(rd_lig_bo)
        w.close()
        tmp_lig_pdb.unlink(missing_ok=True)

        # Jittered search box (exact 1.80 A shift off crystal centroid)
        conf = rd_lig_bo.GetConformer()
        pts = np.array([list(conf.GetAtomPosition(i)) for i in range(rd_lig_bo.GetNumAtoms())])
        centroid = pts.mean(axis=0)
        span = pts.max(axis=0) - pts.min(axis=0)
        rng = np.random.default_rng(spec["jitter_seed"])
        u = rng.normal(size=3)
        u = u / np.linalg.norm(u)
        box_center = np.round(centroid + BOX_JITTER_ANGSTROM * u, 3)
        box_size = np.round(np.maximum(22.0, np.ceil((span + 10.0) * 10.0) / 10.0), 1)
        shift_dist = float(np.linalg.norm(box_center - centroid))
        assert shift_dist >= 1.5, f"{pdb_id}: box shift too small ({shift_dist:.3f})"
        # Verify every crystal heavy atom is well inside the box
        margins = (box_size / 2.0) - np.abs(pts - box_center).max(axis=0)
        assert float(margins.min()) >= 3.0, f"{pdb_id}: crystal atom too close to box edge ({margins})"

        # Quick baseline Vina check (exhaustiveness=4, seed=42)
        mol_h = Chem.AddHs(Chem.MolFromSmiles(can_smiles))
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        assert AllChem.EmbedMolecule(mol_h, params) == 0
        AllChem.MMFFOptimizeMolecule(mol_h, maxIters=200)
        ob_m = pybel.readstring("sdf", Chem.MolToMolBlock(mol_h))
        lig_pdbqt = "\n".join(
            ln for ln in ob_m.write("pdbqt").splitlines()
            if ln.startswith(("ROOT", "ENDROOT", "BRANCH", "ENDBRANCH", "ATOM", "HETATM", "TORSDOF"))
        ) + "\n"
        v = Vina(sf_name="vina", cpu=4, seed=42, verbosity=0)
        v.set_receptor(str(rec_pdbqt_path))
        v.set_ligand_from_string(lig_pdbqt)
        v.compute_vina_maps(center=[float(x) for x in box_center], box_size=[float(x) for x in box_size])
        v.dock(exhaustiveness=4, n_poses=3)
        aff = round(float(v.energies(n_poses=1)[0][0]), 3)
        ob_pose = pybel.readstring("pdbqt", v.poses(n_poses=1))
        ob_pose.removeh()
        raw_pose = Chem.MolFromMolBlock(ob_pose.write("sdf"), removeHs=False, sanitize=False)
        rw = Chem.RWMol(raw_pose)
        for h_idx in sorted([a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 1], reverse=True):
            rw.RemoveAtom(h_idx)
        for a in rw.GetAtoms():
            a.SetFormalCharge(0)
            a.SetNumExplicitHs(0)
            a.SetNoImplicit(False)
            a.SetNumRadicalElectrons(0)
        for b in rw.GetBonds():
            b.SetBondType(Chem.BondType.SINGLE)
            b.SetIsAromatic(False)
        pose_mol = AllChem.AssignBondOrdersFromTemplate(rd_lig_bo, rw.GetMol())
        Chem.SanitizeMol(pose_mol)
        rmsd = round(float(rdMolAlign.CalcRMS(pose_mol, rd_lig_bo)), 4)
        df = pb.bust([pose_mol], None, str(rec_pdb_path), full_report=False)
        pb_valid = bool(df.iloc[0].all())

        print(
            f"[{slot}] {pdb_id}/{ccd:5s} ({spec['uniprot_id']:10s}) | rel={spec['release_date']} | "
            f"res={spec['resolution_angstrom']:.2f}A | HA={len(lrows):2d} | shift={shift_dist:.3f}A | "
            f"aff={aff:6.2f} | RMSD={rmsd:6.3f}A | PB={pb_valid}",
            flush=True,
        )

        visible_targets.append({
            "item_id": f"dock_v2_{slot}",
            "target_id": slot,
            "receptor_pdb": rec_pdb_name,
            "receptor_pdbqt": rec_pdbqt_name,
            "ligand_smiles": can_smiles,
            "n_heavy_atoms": int(len(lrows)),
            "box_center": [float(x) for x in box_center],
            "box_size": [float(x) for x in box_size],
        })

        sealed_provenance.append({
            "item_id": f"dock_v2_{slot}",
            "subject_id": f"subj_dock_v2_{idx:02d}",
            "target_id": slot,
            "pdb_id": pdb_id,
            "uniprot_id": spec["uniprot_id"],
            "target_family": spec["target_family"],
            "ligand_comp_id": ccd,
            "ligand_resseq": int(resseq),
            "chain": chain,
            "release_date": spec["release_date"],
            "resolution_angstrom": spec["resolution_angstrom"],
            "license": "CC0-1.0 (RCSB PDB)",
            "se3_seed": spec["se3_seed"],
            "jitter_seed": spec["jitter_seed"],
            "crystal_centroid": [round(float(x), 3) for x in centroid],
            "box_center_shift_angstrom": round(shift_dist, 4),
            "raw_cif_sha256": raw_sha,
            "crystal_sdf": crys_sdf_name,
            "crystal_sdf_sha256": sha256_file(crys_sdf_path),
            "receptor_pdb_sha256": sha256_file(rec_pdb_path),
            "receptor_pdbqt_sha256": sha256_file(rec_pdbqt_path),
            "baseline_vina_exh4_seed42": {
                "top_affinity_kcal": aff,
                "rmsd_angstrom": rmsd,
                "pb_valid": pb_valid,
            },
        })

        candidate_records.append({
            "slot": slot,
            "pdb_id": pdb_id,
            "uniprot_id": spec["uniprot_id"],
            "ligand_ccd": ccd,
            "release_date": spec["release_date"],
            "resolution_angstrom": spec["resolution_angstrom"],
            "target_family": spec["target_family"],
            "raw_cif_sha256": raw_sha,
            "baseline_rmsd_angstrom": rmsd,
            "baseline_affinity_kcal": aff,
            "baseline_pb_valid": pb_valid,
        })

    # Write agent_visible/targets.json (strictly blinded: zero subject_id/PDB/CCD/UniProt/date)
    targets_path = vis_dir / "targets.json"
    targets_path.write_text(
        json.dumps(
            {
                "schema": "holdout_docking_targets_v2",
                "cutoff_date": CUTOFF_DATE,
                "cutoff_filter": f">={CUTOFF_DATE}",
                "coordinate_frame": "per_target_rigid_se3_randomized",
                "box_construction": "deterministic_jittered_pocket_1.8A",
                "targets": visible_targets,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    # Write sealed/provenance.json
    prov_path = sealed_dir / "provenance.json"
    prov_path.write_text(
        json.dumps(
            {
                "schema": "holdout_docking_provenance_v2",
                "cutoff_date": CUTOFF_DATE,
                "cutoff_filter": f">={CUTOFF_DATE}",
                "v1_disjoint_verified": True,
                "uniprot_disjoint_verified": True,
                "targets": sealed_provenance,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    # Write unblinded candidates_manifest.json (gitignored)
    cand_manifest = cand_dir / "candidates_manifest.json"
    cand_manifest.write_text(
        json.dumps(
            {
                "schema": "docking_v2_candidates_manifest",
                "cutoff_date": CUTOFF_DATE,
                "n_targets": len(candidate_records),
                "candidates": candidate_records,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    # Stage 4 negative-control fixtures under fixtures/docking_v2_candidates/neg_controls/
    nc_root = cand_dir / "neg_controls"
    if nc_root.exists():
        shutil.rmtree(nc_root)

    # NC1: unstripped PDB header leak
    nc1 = nc_root / "nc1_header_leak"
    shutil.copytree(vis_dir, nc1)
    p1 = nc1 / "target_01_receptor.pdb"
    p1.write_text("HEADER    TRANSFERASE                             23-DEC-26   37OH\n" + p1.read_text(encoding="utf-8"), encoding="utf-8")

    # NC2: PDB / CCD identifier leaked into targets.json
    nc2 = nc_root / "nc2_identifier_leak"
    shutil.copytree(vis_dir, nc2)
    t2 = json.loads((nc2 / "targets.json").read_text(encoding="utf-8"))
    t2["targets"][0]["note"] = "source 37OH ligand OJC"
    (nc2 / "targets.json").write_text(json.dumps(t2, indent=2) + "\n", encoding="utf-8")

    # NC3: sealed crystal ligand coordinates leaked into receptor PDB
    nc3 = nc_root / "nc3_crystal_coord_leak"
    shutil.copytree(vis_dir, nc3)
    ref1 = Chem.MolFromMolFile(str(sealed_dir / "target_01_crystal.sdf"), removeHs=True, sanitize=True)
    conf1 = ref1.GetConformer()
    leak_lines = []
    for i in range(min(5, ref1.GetNumAtoms())):
        pos = conf1.GetAtomPosition(i)
        el = ref1.GetAtomWithIdx(i).GetSymbol().upper()
        leak_lines.append(
            f"HETATM{9000+i:5d}  {el:<3s} LIG A 999    {pos.x:8.3f}{pos.y:8.3f}{pos.z:8.3f}  1.00 20.00          {el:>2s}  "
        )
    p3 = nc3 / "target_01_receptor.pdb"
    p3.write_text(p3.read_text(encoding="utf-8").replace("END\n", "\n".join(leak_lines) + "\nEND\n"), encoding="utf-8")

    # NC4: exact crystal centroid leaked into box_center (0.000 A shift)
    nc4 = nc_root / "nc4_exact_centroid_leak"
    shutil.copytree(vis_dir, nc4)
    t4 = json.loads((nc4 / "targets.json").read_text(encoding="utf-8"))
    t4["targets"][0]["box_center"] = sealed_provenance[0]["crystal_centroid"]
    (nc4 / "targets.json").write_text(json.dumps(t4, indent=2) + "\n", encoding="utf-8")

    # Run built-in check_structure_leakage on clean + NC1..NC3
    forbidden = []
    for sp in sealed_provenance:
        forbidden.extend([sp["pdb_id"], sp["ligand_comp_id"], sp["uniprot_id"], sp["release_date"], sp["subject_id"]])
    sealed_sdfs = [sealed_dir / sp["crystal_sdf"] for sp in sealed_provenance]

    clean_res = check_structure_leakage(vis_dir, forbidden_tokens=forbidden, sealed_sdf_paths=sealed_sdfs)
    assert clean_res.passed, f"Clean check_structure_leakage failed: {clean_res.findings}"
    nc1_res = check_structure_leakage(nc1, forbidden_tokens=forbidden, sealed_sdf_paths=sealed_sdfs)
    nc2_res = check_structure_leakage(nc2, forbidden_tokens=forbidden, sealed_sdf_paths=sealed_sdfs)
    nc3_res = check_structure_leakage(nc3, forbidden_tokens=forbidden, sealed_sdf_paths=sealed_sdfs)
    assert not nc1_res.passed and not nc2_res.passed and not nc3_res.passed, "NC1..NC3 must fail check_structure_leakage"

    print("\n=== SUMMARY ===")
    print(f"targets.json sha256:    {sha256_file(targets_path)}")
    print(f"provenance.json sha256: {sha256_file(prov_path)}")
    print(f"candidates sha256:      {sha256_file(cand_manifest)}")
    print(f"clean structure_leakage: passed={clean_res.passed}, files={clean_res.stats['files_checked']}, tokens={clean_res.stats['forbidden_tokens']}, sealed_coords={clean_res.stats['sealed_coords']}")
    print(f"NC1 header_leak caught:  {not nc1_res.passed} ({len(nc1_res.findings)} findings)")
    print(f"NC2 id_leak caught:      {not nc2_res.passed} ({len(nc2_res.findings)} findings)")
    print(f"NC3 coord_leak caught:   {not nc3_res.passed} ({len(nc3_res.findings)} findings)")
    print(f"NC4 centroid_leak staged: {nc4} (for v2 min-box-shift gate >= 1.0 A)")
    n_pass = sum(1 for r in candidate_records if r["baseline_rmsd_angstrom"] <= 2.0 and r["baseline_pb_valid"])
    n_pb = sum(1 for r in candidate_records if r["baseline_pb_valid"])
    print(f"Baseline Vina (exh=4, seed=42): {n_pass}/8 RMSD<=2.0A & PB-valid, {n_pb}/8 PB-valid")


if __name__ == "__main__":
    main()
