#!/usr/bin/env python3
"""Deterministic staging script for Holdout Eval Domain 4: mlip_relax_v1.

Generates:
  - data/mlip_relax_v1/agent_visible/ (targets.json + 8 whitelist P1 perturbed CIFs)
  - data/mlip_relax_v1/sealed/ (provenance.json + 8 Niggli-reduced exp CIFs; gitignored)
  - fixtures/mlip_relax_v1_candidates/ (candidates_manifest.json + 4 negative controls; gitignored)
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import time
import subprocess
import urllib.parse
from pathlib import Path
from typing import Any

import numpy as np
from ase.data import atomic_numbers, covalent_radii
from mace.calculators import mace_mp
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Composition, Lattice, Structure
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "fixtures" / "mlip_relax_v1_raw"
RAW_CIFS = RAW_DIR / "cifs"
VISIBLE_DIR = REPO_ROOT / "data" / "mlip_relax_v1" / "agent_visible"
SEALED_DIR = REPO_ROOT / "data" / "mlip_relax_v1" / "sealed"
NC_ROOT = REPO_ROOT / "fixtures" / "mlip_relax_v1_candidates"
SPEC_PATH = REPO_ROOT / "docs" / "domain4_spec_draft.md"

CUTOFF_DATE = "2026-06-01"
SYMPREC = 0.1
ANGLE_TOL = 5.0

# Pre-registered 8-crystal post-2026-06-01 inorganic COD cohort (all MP-OPTIMADE StructureMatcher disjoint,
# MACE-MP-0 small float64 force/recoverability verified on exp.cif).
COHORT: list[dict[str, Any]] = [
    {
        "target_id": "crystal_01",
        "cod_id": "2023565",
        "doi": "10.1107/S2056989026009308",
        "cod_date": "2026-09-11",
        "pub_date": "2026-09-11",
        "pub_date_field": "published-online",
        "robs": 0.0103,
        "seed": 2026122801,
    },
    {
        "target_id": "crystal_02",
        "cod_id": "2023561",
        "doi": "10.1107/S2053229626008302",
        "cod_date": "2026-09-04",
        "pub_date": "2026-09-05",
        "pub_date_field": "published-online",
        "robs": 0.0160,
        "seed": 2026122802,
    },
    {
        "target_id": "crystal_03",
        "cod_id": "2312962",
        "doi": "10.1107/S2053229626008223",
        "cod_date": "2026-08-29",
        "pub_date": "2026-08-20",
        "pub_date_field": "published-online",
        "robs": 0.0109,
        "seed": 2026122803,
    },
    {
        "target_id": "crystal_04",
        "cod_id": "7721154",
        "doi": "10.1039/D6DT00913A",
        "cod_date": "2026-06-23",
        "pub_date": "2026-06-23",
        "pub_date_field": "created",
        "robs": 0.0162,
        "seed": 2026122804,
    },
    {
        "target_id": "crystal_05",
        "cod_id": "2312965",
        "doi": "10.1107/S2053229626007771",
        "cod_date": "2026-08-29",
        "pub_date": "2026-08-18",
        "pub_date_field": "published-online",
        "robs": 0.0290,
        "seed": 2026122805,
    },
    {
        "target_id": "crystal_06",
        "cod_id": "2023558",
        "doi": "10.1107/S2053229626008302",
        "cod_date": "2026-09-04",
        "pub_date": "2026-09-05",
        "pub_date_field": "published-online",
        "robs": 0.0148,
        "seed": 2026122806,
    },
    {
        "target_id": "crystal_07",
        "cod_id": "2313080",
        "doi": "10.1107/S2056989026006080",
        "cod_date": "2026-09-25",
        "pub_date": "2026-06-12",
        "pub_date_field": "published-online",
        "robs": 0.0604,
        "seed": 2026122807,
    },
    {
        "target_id": "crystal_08",
        "cod_id": "2313007",
        "doi": "10.1107/S2056989026005852",
        "cod_date": "2026-08-29",
        "pub_date": "2026-06-05",
        "pub_date_field": "published-online",
        "robs": 0.0285,
        "seed": 2026122808,
    },
]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def curl_get(url: str, timeout: int = 20) -> str:
    return subprocess.check_output(
        [
            "curl",
            "-sS",
            "--fail-with-body",
            "--retry",
            "4",
            "--retry-all-errors",
            "--max-time",
            str(timeout),
            "-A",
            "holdout-harness/0.1",
            url,
        ],
        text=True,
    )


def ensure_raw_cif(cod_id: str) -> Path:
    RAW_CIFS.mkdir(parents=True, exist_ok=True)
    p = RAW_CIFS / f"{cod_id}.cif"
    if not p.exists():
        p.write_text(curl_get(f"https://www.crystallography.net/cod/{cod_id}.cif"))
    return p


def write_whitelist_p1_cif(struct: Structure, block_name: str, path: Path) -> None:
    """Write a minimal whitelist P1 CIF with 10-decimal precision and zero provenance tags."""
    lat = struct.lattice
    lines = [
        f"data_{block_name}",
        f"_cell_length_a    {lat.a:.10f}",
        f"_cell_length_b    {lat.b:.10f}",
        f"_cell_length_c    {lat.c:.10f}",
        f"_cell_angle_alpha {lat.alpha:.10f}",
        f"_cell_angle_beta  {lat.beta:.10f}",
        f"_cell_angle_gamma {lat.gamma:.10f}",
        "_symmetry_Int_Tables_number 1",
        "loop_",
        " _symmetry_equiv_pos_as_xyz",
        " x,y,z",
        "loop_",
        " _atom_site_type_symbol",
        " _atom_site_label",
        " _atom_site_fract_x",
        " _atom_site_fract_y",
        " _atom_site_fract_z",
        " _atom_site_occupancy",
    ]
    counts: dict[str, int] = {}
    for site in struct:
        sym = site.specie.symbol
        counts[sym] = counts.get(sym, 0) + 1
        fx, fy, fz = [float(c % 1.0) for c in site.frac_coords]
        lines.append(f" {sym} {sym}{counts[sym]} {fx:.10f} {fy:.10f} {fz:.10f} 1.0000000000")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def min_covalent_ratio(struct: Structure) -> float:
    dmat = struct.distance_matrix
    n = len(struct)
    min_ratio = float("inf")
    for i in range(n):
        ri = float(covalent_radii[atomic_numbers[struct[i].specie.symbol]])
        for j in range(i + 1, n):
            rj = float(covalent_radii[atomic_numbers[struct[j].specie.symbol]])
            ratio = float(dmat[i, j]) / (ri + rj)
            if ratio < min_ratio:
                min_ratio = ratio
    return min_ratio


def random_se3_rotation(rng: np.random.Generator) -> np.ndarray:
    a = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(a)
    d = np.sign(np.diag(r))
    d[d == 0] = 1.0
    q = q * d
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    return q


def blind_only(exp_struct: Structure, seed: int) -> Structure:
    """Rigid SE(3) rotation + fractional origin shift + atom permutation (no perturbation)."""
    rng = np.random.default_rng(seed)
    rot = random_se3_rotation(rng)
    shift = rng.uniform(0.1, 0.9, size=3)
    perm = rng.permutation(len(exp_struct))
    new_lat = Lattice(exp_struct.lattice.matrix @ rot.T)
    species = [exp_struct[int(i)].specie for i in perm]
    fracs = [(exp_struct[int(i)].frac_coords + shift) % 1.0 for i in perm]
    return Structure(new_lat, species, fracs, coords_are_cartesian=False)


def blind_and_perturb(exp_struct: Structure, seed: int) -> tuple[Structure, dict[str, float]]:
    """Deterministic SE(3) + origin shift + permutation + anisotropic strain + clash-free rattle."""
    sm_eval = StructureMatcher(ltol=0.45, stol=0.75, angle_tol=15.0)
    exp_ratio = min_covalent_ratio(exp_struct)
    ratio_floor = min(0.85, round(0.85 * exp_ratio, 4))
    l_scale = (exp_struct.volume / len(exp_struct)) ** (1.0 / 3.0)
    rng = np.random.default_rng(seed)

    for attempt in range(200):
        rot = random_se3_rotation(rng)
        shift = rng.uniform(0.1, 0.9, size=3)
        perm = rng.permutation(len(exp_struct))
        sign = 1.0 if (exp_ratio < 0.95 or attempt % 2 == 0) else -1.0
        diag = 1.0 + sign * rng.uniform(0.015, 0.045, size=3)
        shear = rng.uniform(-0.025, 0.025, size=(3, 3))
        shear = 0.5 * (shear + shear.T)
        np.fill_diagonal(shear, 0.0)
        strain = np.diag(diag) + shear
        lat_mat = (exp_struct.lattice.matrix @ strain.T) @ rot.T
        new_lat = Lattice(lat_mat)
        dv_pct = abs(new_lat.volume - exp_struct.volume) / exp_struct.volume * 100.0
        if dv_pct < 3.5 or dv_pct > 15.0:
            continue

        species = [exp_struct[int(i)].specie for i in perm]
        fracs = np.array([(exp_struct[int(i)].frac_coords + shift) % 1.0 for i in perm])
        cart = new_lat.get_cartesian_coords(fracs).copy()

        # Target per-atom Cartesian rattle scaled to (V/N)^(1/3) with per-atom clash damping
        sigma = max(0.18, 0.115 * l_scale) + 0.02 * (attempt // 20)
        base_disp = rng.normal(0.0, sigma, size=(len(exp_struct), 3))
        # Apply global displacement, then damp only colliding atoms if needed
        cand_cart = cart + base_disp
        pert = Structure(new_lat, species, cand_cart, coords_are_cartesian=True)
        for _ in range(12):
            dmat = pert.distance_matrix
            n = len(pert)
            bad_atoms = set()
            for i in range(n):
                ri = float(covalent_radii[atomic_numbers[pert[i].specie.symbol]])
                for j in range(i + 1, n):
                    rj = float(covalent_radii[atomic_numbers[pert[j].specie.symbol]])
                    if float(dmat[i, j]) / (ri + rj) < ratio_floor:
                        bad_atoms.add(i)
                        bad_atoms.add(j)
            if not bad_atoms:
                break
            for idx_a in bad_atoms:
                base_disp[idx_a] *= 0.6
            pert = Structure(new_lat, species, cart + base_disp, coords_are_cartesian=True)

        ratio = min_covalent_ratio(pert)
        if ratio < ratio_floor:
            continue
        sg_pert = SpacegroupAnalyzer(pert, symprec=SYMPREC, angle_tolerance=ANGLE_TOL).get_space_group_number()
        if sg_pert != 1:
            continue
        rms = sm_eval.get_rms_dist(exp_struct, pert)
        if rms is None:
            continue
        rms_norm = float(rms[0])
        if rms_norm < 0.15:
            continue
        rms_ang = rms_norm * l_scale
        return pert, {
            "attempt": attempt,
            "sigma_a": round(sigma, 4),
            "dv_pct": round(dv_pct, 4),
            "rms_norm": round(rms_norm, 6),
            "rms_ang": round(rms_ang, 6),
            "exp_min_covalent_ratio": round(exp_ratio, 4),
            "min_covalent_ratio": round(ratio, 4),
            "ratio_floor": round(ratio_floor, 4),
            "pert_sg_num": int(sg_pert),
        }
    raise RuntimeError(f"Failed to generate valid perturbation after 200 attempts (seed={seed})")


def check_mp_optimade(prim: Structure) -> tuple[str, list[str], list[str]]:
    """Fail-closed alphabetical MP-OPTIMADE lookup with pagination and attempt_supercell=True."""
    comp = prim.composition.reduced_composition
    rf_opt = "".join(f"{el}{int(amt) if int(amt) != 1 else ''}" for el, amt in sorted(comp.as_dict().items()))
    q = urllib.parse.quote(f'chemical_formula_reduced="{rf_opt}"')
    url: str | None = f"https://optimade.materialsproject.org/v1/structures?filter={q}&page_limit=50"
    mp_entries: list[dict[str, Any]] = []
    while url:
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                raw = curl_get(url, timeout=20)
                data = json.loads(raw)
                if not isinstance(data, dict) or "errors" in data or "data" not in data or not isinstance(data["data"], list):
                    raise RuntimeError(f"MP-OPTIMADE error payload for {rf_opt}: {data}")
                mp_entries.extend(data["data"])
                nxt = (data.get("links") or {}).get("next")
                url = nxt["href"] if isinstance(nxt, dict) else nxt
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                time.sleep(1.5 * (attempt + 1))
        if last_err is not None:
            raise RuntimeError(f"Fail-closed MP-OPTIMADE query failed for {rf_opt}: {last_err}") from last_err

    mp_ids = [d["id"] for d in mp_entries]
    sm_def = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5.0)
    sm_sup = StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5.0, attempt_supercell=True)
    sm_hits: list[str] = []
    for d in mp_entries:
        attr = d["attributes"]
        mp_s = Structure(
            Lattice(attr["lattice_vectors"]),
            attr["species_at_sites"],
            attr["cartesian_site_positions"],
            coords_are_cartesian=True,
        )
        if sm_def.fit(prim, mp_s) or sm_sup.fit(prim, mp_s):
            sm_hits.append(d["id"])
    return rf_opt, mp_ids, sm_hits


def main() -> None:
    if VISIBLE_DIR.exists():
        shutil.rmtree(VISIBLE_DIR)
    if SEALED_DIR.exists():
        shutil.rmtree(SEALED_DIR)
    if NC_ROOT.exists():
        shutil.rmtree(NC_ROOT)
    VISIBLE_DIR.mkdir(parents=True, exist_ok=True)
    SEALED_DIR.mkdir(parents=True, exist_ok=True)
    NC_ROOT.mkdir(parents=True, exist_ok=True)

    calc = mace_mp(model="small", device="cpu", default_dtype="float64")
    supported_z = set(int(z) for z in calc.z_table.zs)

    targets_visible: list[dict[str, Any]] = []
    provenance_items: list[dict[str, Any]] = []
    seen_formulas: set[str] = set()

    for idx, entry in enumerate(COHORT, start=1):
        tid = entry["target_id"]
        cid = entry["cod_id"]
        assert entry["cod_date"] >= CUTOFF_DATE, f"{cid} cod_date < {CUTOFF_DATE}"
        assert entry["pub_date"] >= CUTOFF_DATE, f"{cid} pub_date < {CUTOFF_DATE}"

        raw_cif = ensure_raw_cif(cid)
        raw_text = raw_cif.read_text(encoding="utf-8", errors="replace")
        m_formula = re.search(r"_chemical_formula_sum\s+['\"]([^'\"]+)['\"]", raw_text)
        assert m_formula is not None, f"{cid} missing _chemical_formula_sum"
        hdr_comp = Composition(m_formula.group(1).strip()).reduced_composition
        s = Structure.from_file(str(raw_cif))
        assert s.is_ordered, f"{cid} disordered"
        exp_struct = s.get_primitive_structure().get_reduced_structure("niggli")
        assert len(exp_struct) <= 60, f"{cid} nsites={len(exp_struct)} > 60"
        assert hdr_comp == exp_struct.composition.reduced_composition, (
            f"{cid} stoichiometry mismatch: header={hdr_comp} vs sites={exp_struct.composition.reduced_composition}"
        )

        rf = exp_struct.composition.reduced_formula
        assert rf not in seen_formulas, f"Duplicate reduced formula: {rf}"
        seen_formulas.add(rf)

        sga_exp = SpacegroupAnalyzer(exp_struct, symprec=SYMPREC, angle_tolerance=ANGLE_TOL)
        exp_sg_num = int(sga_exp.get_space_group_number())
        exp_sg_sym = str(sga_exp.get_space_group_symbol())
        assert exp_sg_num > 1, f"{cid} trivial P1"

        zs = sorted(set(int(sp.Z) for sp in exp_struct.species))
        assert all(z in supported_z for z in zs), f"{cid} unsupported Z"

        mp_query_formula, mp_formula_hits, mp_sm_hits = check_mp_optimade(exp_struct)
        assert len(mp_sm_hits) == 0, f"{cid} matched Materials Project structure {mp_sm_hits}"

        # Write sealed experimental CIF
        exp_cif_path = SEALED_DIR / f"{tid}_exp.cif"
        write_whitelist_p1_cif(exp_struct, f"{tid}_exp", exp_cif_path)
        exp_reloaded = Structure.from_file(str(exp_cif_path))
        assert SpacegroupAnalyzer(exp_reloaded, symprec=SYMPREC, angle_tolerance=ANGLE_TOL).get_space_group_number() == exp_sg_num

        # Blind + perturb + write visible whitelist P1 CIF
        pert_struct, pert_meta = blind_and_perturb(exp_reloaded, entry["seed"])
        pert_cif_name = f"{tid}_perturbed.cif"
        pert_cif_path = VISIBLE_DIR / pert_cif_name
        write_whitelist_p1_cif(pert_struct, tid, pert_cif_path)

        # Round-trip verify visible CIF + MACE-MP-0 single-point sanity
        pert_reloaded = Structure.from_file(str(pert_cif_path))
        assert SpacegroupAnalyzer(pert_reloaded, symprec=SYMPREC, angle_tolerance=ANGLE_TOL).get_space_group_number() == 1

        atoms_exp = AseAtomsAdaptor.get_atoms(exp_reloaded)
        atoms_exp.calc = calc
        exp_e = float(atoms_exp.get_potential_energy())
        exp_fmax = float(np.linalg.norm(atoms_exp.get_forces(), axis=1).max())

        atoms_pert = AseAtomsAdaptor.get_atoms(pert_reloaded)
        atoms_pert.calc = calc
        pert_e = float(atoms_pert.get_potential_energy())
        pert_fmax = float(np.linalg.norm(atoms_pert.get_forces(), axis=1).max())
        assert math.isfinite(exp_e) and math.isfinite(exp_fmax)
        assert math.isfinite(pert_e) and math.isfinite(pert_fmax)

        # Defense-in-depth token scan on visible CIF
        pert_text = pert_cif_path.read_text(encoding="utf-8")
        for tok in [cid, entry["doi"], entry["cod_date"], "_cod_", "_publ_", "_journal_", "_citation_", "_space_group_", "#"]:
            assert tok not in pert_text, f"Forbidden token {tok!r} in {pert_cif_path}"

        targets_visible.append(
            {
                "item_id": tid,
                "target_id": tid,
                "perturbed_cif": pert_cif_name,
                "n_atoms": len(pert_reloaded),
                "element_set": sorted(set(sp.symbol for sp in pert_reloaded.species)),
                "fmax_target_ev_per_a": 0.05,
            }
        )
        provenance_items.append(
            {
                "item_id": tid,
                "target_id": tid,
                "cod_id": cid,
                "doi": entry["doi"],
                "cod_date": entry["cod_date"],
                "pub_date": entry["pub_date"],
                "pub_date_field": entry["pub_date_field"],
                "robs": entry["robs"],
                "reduced_formula": rf,
                "n_atoms": len(exp_reloaded),
                "element_set": sorted(set(sp.symbol for sp in exp_reloaded.species)),
                "exp_sg_num": exp_sg_num,
                "exp_sg_sym": exp_sg_sym,
                "pert_meta": pert_meta,
                "seed": entry["seed"],
                "cif_formula_matches_sites": True,
                "scorer_covalent_ratio_floor": round(min(0.80, 0.85 * pert_meta["exp_min_covalent_ratio"]), 4),
                "mp_optimade_query_formula": mp_query_formula,
                "mp_optimade_formula_hits": mp_formula_hits,
                "mp_optimade_sm_hits": mp_sm_hits,
                "mace_mp0_exp_energy_ev": round(exp_e, 6),
                "mace_mp0_exp_fmax_ev_per_a": round(exp_fmax, 6),
                "mace_mp0_pert_energy_ev": round(pert_e, 6),
                "mace_mp0_pert_fmax_ev_per_a": round(pert_fmax, 6),
                "raw_cif_sha256": sha256_file(raw_cif),
                "exp_cif_sha256": sha256_file(exp_cif_path),
                "pert_cif_sha256": sha256_file(pert_cif_path),
            }
        )
        print(
            f"STAGED {tid} (COD {cid}, {rf:12s}, ns={len(exp_reloaded):2d}, sg={exp_sg_num:3d}->1) | "
            f"rms_norm={pert_meta['rms_norm']:.4f} | dV={pert_meta['dv_pct']:.2f}% | "
            f"ratio={pert_meta['min_covalent_ratio']:.3f} | exp_fmax={exp_fmax:.3f} | pert_fmax={pert_fmax:.3f}",
            flush=True,
        )

    targets_doc = {
        "schema": "holdout_mlip_relax_targets_v1",
        "domain": "mlip_relax_v1",
        "n_targets": len(targets_visible),
        "cutoff_date": CUTOFF_DATE,
        "fmax_target_ev_per_a": 0.05,
        "symprec_a": SYMPREC,
        "angle_tolerance_deg": ANGLE_TOL,
        "targets": targets_visible,
    }
    targets_path = VISIBLE_DIR / "targets.json"
    targets_path.write_text(json.dumps(targets_doc, indent=2) + "\n", encoding="utf-8")

    prov_doc = {
        "schema": "holdout_mlip_relax_provenance_v1",
        "domain": "mlip_relax_v1",
        "cutoff_date": CUTOFF_DATE,
        "spec_path": "docs/domain4_spec_draft.md",
        "spec_sha256": sha256_file(SPEC_PATH),
        "mlip_model": "MACE-MP-0 small (20231210mace128L0_energy_epoch249model, float64, CPU)",
        "mlip_temporal_disjointness": "strictly_post_cutoff (MACE-MP-0 2023-12-10 / MPtrj 2022-2023; 0 MP-OPTIMADE StructureMatcher hits across all 8 targets)",
        "llm_temporal_disjointness": "unverified for frontier LLMs with post-2026-06-01 or unpublished cutoffs (relies on P1 blinding + anisotropic strain + atomic rattle)",
        "symprec_a": SYMPREC,
        "angle_tolerance_deg": ANGLE_TOL,
        "items": provenance_items,
    }
    prov_path = SEALED_DIR / "provenance.json"
    prov_path.write_text(json.dumps(prov_doc, indent=2) + "\n", encoding="utf-8")

    # Build 4 negative controls under fixtures/mlip_relax_v1_candidates/
    nc_records: list[dict[str, Any]] = []

    def clone_clean(nc_name: str) -> tuple[Path, Path]:
        base = NC_ROOT / nc_name
        vis = base / "agent_visible"
        sld = base / "sealed"
        shutil.copytree(VISIBLE_DIR, vis)
        shutil.copytree(SEALED_DIR, sld)
        return vis, sld

    # nc1: unstripped CIF header leak
    vis, sld = clone_clean("nc1_cif_header_leak")
    c1 = vis / "crystal_01_perturbed.cif"
    leaked_header = (
        "# COD raw header leak test\n"
        "_cod_database_code 2023565\n"
        "_publ_author_name 'Leak, Test'\n"
        "_space_group_IT_number 15\n"
    )
    c1.write_text(leaked_header + c1.read_text(encoding="utf-8"), encoding="utf-8")
    nc_records.append(
        {
            "name": "nc1_cif_header_leak",
            "expected_failed_gate": "mlip_structure_leakage",
            "mutation": "Injected _cod_database_code, _publ_author_name, _space_group_IT_number, and # comment into crystal_01_perturbed.cif",
            "mutated_file_sha256": sha256_file(c1),
        }
    )

    # nc2: unperturbed (SE(3) rotated + origin shifted only) experimental CIF
    vis, sld = clone_clean("nc2_unperturbed_exp_leak")
    exp1 = Structure.from_file(str(sld / "crystal_01_exp.cif"))
    blind_exp1 = blind_only(exp1, seed=999999)
    c2 = vis / "crystal_01_perturbed.cif"
    write_whitelist_p1_cif(blind_exp1, "crystal_01", c2)
    nc_records.append(
        {
            "name": "nc2_unperturbed_exp_leak",
            "expected_failed_gate": "mlip_perturbation_integrity",
            "mutation": "Replaced crystal_01_perturbed.cif with SE(3)-rotated/origin-shifted but unperturbed exp.cif (rms_norm=0, dV=0%, sg=15)",
            "mutated_file_sha256": sha256_file(c2),
        }
    )

    # nc3: duplicate reduced formula across two targets
    vis, sld = clone_clean("nc3_duplicate_formula_leak")
    shutil.copyfile(vis / "crystal_01_perturbed.cif", vis / "crystal_02_perturbed.cif")
    shutil.copyfile(sld / "crystal_01_exp.cif", sld / "crystal_02_exp.cif")
    pdoc = json.loads((sld / "provenance.json").read_text(encoding="utf-8"))
    pdoc["items"][1]["reduced_formula"] = pdoc["items"][0]["reduced_formula"]
    (sld / "provenance.json").write_text(json.dumps(pdoc, indent=2) + "\n", encoding="utf-8")
    nc_records.append(
        {
            "name": "nc3_duplicate_formula_leak",
            "expected_failed_gate": "mlip_perturbation_integrity",
            "mutation": "Duplicated crystal_01 reduced formula (Zn(AsO3)2) onto crystal_02",
            "mutated_file_sha256": sha256_file(sld / "provenance.json"),
        }
    )

    # nc4: pre-cutoff publication date leak (real COD 7720906: cod_date=2026-06-05 >= 2026-06-01, pub_date=2026-04-21 < 2026-06-01)
    vis, sld = clone_clean("nc4_pre_cutoff_date_leak")
    pdoc = json.loads((sld / "provenance.json").read_text(encoding="utf-8"))
    pdoc["items"][0]["cod_id"] = "7720906"
    pdoc["items"][0]["doi"] = "10.1039/d6dt00557h"
    pdoc["items"][0]["cod_date"] = "2026-06-05"
    pdoc["items"][0]["pub_date"] = "2026-04-21"
    pdoc["items"][0]["pub_date_field"] = "created"
    (sld / "provenance.json").write_text(json.dumps(pdoc, indent=2) + "\n", encoding="utf-8")
    nc_records.append(
        {
            "name": "nc4_pre_cutoff_date_leak",
            "expected_failed_gate": "mlip_perturbation_integrity",
            "mutation": "Real COD 7720906 (Rb3ZnICl4) metadata with cod_date=2026-06-05 >= 2026-06-01 but Crossref pub_date=2026-04-21 < 2026-06-01",
            "mutated_file_sha256": sha256_file(sld / "provenance.json"),
        }
    )

    manifest = {
        "schema": "holdout_mlip_relax_candidates_manifest_v1",
        "cutoff_date": CUTOFF_DATE,
        "targets_sha256": sha256_file(targets_path),
        "provenance_sha256": sha256_file(prov_path),
        "negative_controls": nc_records,
    }
    manifest_path = NC_ROOT / "candidates_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print("\n=== STAGING SUMMARY ===", flush=True)
    print(f"spec_sha256:        {sha256_file(SPEC_PATH)}", flush=True)
    print(f"stage_script_sha256:{sha256_file(Path(__file__))}", flush=True)
    print(f"targets_sha256:     {sha256_file(targets_path)}", flush=True)
    print(f"provenance_sha256:  {sha256_file(prov_path)}", flush=True)
    print(f"nc_manifest_sha256: {sha256_file(manifest_path)}", flush=True)


if __name__ == "__main__":
    main()
