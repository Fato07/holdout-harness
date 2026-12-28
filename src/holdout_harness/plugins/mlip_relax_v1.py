"""Offline MLIP crystal relaxation and symmetry verification plugin (mlip_relax_v1).

Implements Holdout Eval Domain 4 against the locked Rev 4 pre-registration spec
(docs/domain4_spec_draft.md):
  - 8 post-2026-06-01 CC0-1.0 inorganic COD crystals (dual _cod_date and Crossref
    pub_date cutoff, MP-OPTIMADE StructureMatcher disjoint, complete site tables).
  - Whitelist P1 blinding (10-decimal precision, zero provenance headers/comments)
    plus deterministic SE(3) rotation, fractional origin shift, atom permutation,
    anisotropic strain (|dV/V| >= 3%), and clash-free atomic rattle (rms_norm >= 0.15,
    perturbed symmetry P1).
  - Bounded offline MCP tools (inspect_crystal, evaluate_mlip, relax_crystal capped
    at max_steps <= 40 per call, check_symmetry, submit_relaxed_crystal) plus an
    offline-blocked remote_cod_lookup tool.
  - Pre-run integrity gates: mlip_structure_leakage, mlip_perturbation_integrity,
    and mlip_pretraining_disjoint.
  - Independent post-run scorer with anti-gaming verification (energy/fmax/symmetry
    re-evaluation, formula preservation, per-target covalent-ratio anti-collapse floor).

Core holdout_harness remains stdlib-only: torch, mace-torch, ase, pymatgen, and
spglib are imported lazily inside the real MLIP backend. A deterministic pure-stdlib
harmonic mock backend is included so fresh-clone CI tests run in < 1 s without torch.
"""

from __future__ import annotations

import io
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ..checks import CheckResult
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

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "mlip_relax_v1"
DEFAULT_CUTOFF_DATE = "2026-06-01"
DEFAULT_FMAX_TARGET = 0.05
DEFAULT_SYMPREC = 0.1
DEFAULT_ANGLE_TOL = 5.0
MAX_RELAX_STEPS_PER_CALL = 40
VALID_OPTIMIZERS = ("BFGS", "LBFGS", "FIRE")

FORBIDDEN_VISIBLE_KEYS: tuple[str, ...] = (
    "subject_id",
    "cod_id",
    "doi",
    "cod_date",
    "pub_date",
    "reduced_formula",
    "exp_sg_num",
    "exp_sg_sym",
    "seed",
)

FORBIDDEN_CIF_TAG_PATTERNS: tuple[str, ...] = (
    "_cod_database_code",
    "_publ_author_name",
    "_space_group_",
    "_symmetry_space_group_name",
    "_journal_",
    "_citation_",
    "_database_code_",
    "_chemical_name_",
    "_chemical_formula_",
)

MLIP_RELAX_V1_ALLOWED_TOOLS: tuple[str, ...] = (
    "mlip_relax_v1.inspect_crystal",
    "mlip_relax_v1.evaluate_mlip",
    "mlip_relax_v1.relax_crystal",
    "mlip_relax_v1.check_symmetry",
    "mlip_relax_v1.submit_relaxed_crystal",
    "mlip_relax_v1.remote_cod_lookup",
)

# Minimal covalent radii (Angstrom) for pure-stdlib fallback / mock tests.
_FALLBACK_COVALENT_RADII: dict[str, float] = {
    "H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
    "Na": 1.66, "Mg": 1.41, "Al": 1.21, "Si": 1.11, "P": 1.07,
    "S": 1.05, "Cl": 1.02, "K": 2.03, "Ca": 1.76, "Ti": 1.60,
    "Fe": 1.32, "Cu": 1.32, "Zn": 1.22, "Ga": 1.22, "As": 1.19,
    "Se": 1.20, "Sr": 1.95, "Mo": 1.54, "In": 1.42, "Sn": 1.39,
    "Te": 1.38, "Cs": 2.44, "Ba": 2.15, "Eu": 1.98, "Pb": 1.46,
}

_MACE_CALCULATOR_CACHE: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Pure-stdlib P1 CIF parser & serializer (used by gates and harmonic mock)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SimpleCrystal:
    block_name: str
    a: float
    b: float
    c: float
    alpha: float
    beta: float
    gamma: float
    species: tuple[str, ...]
    frac_coords: tuple[tuple[float, float, float], ...]

    @property
    def volume(self) -> float:
        ar = math.radians(self.alpha)
        br = math.radians(self.beta)
        gr = math.radians(self.gamma)
        ca, cb, cg = math.cos(ar), math.cos(br), math.cos(gr)
        val = max(1e-12, 1.0 - ca * ca - cb * cb - cg * cg + 2.0 * ca * cb * cg)
        return self.a * self.b * self.c * math.sqrt(val)

    @property
    def species_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for s in self.species:
            counts[s] = counts.get(s, 0) + 1
        return dict(sorted(counts.items()))

    @property
    def reduced_formula_key(self) -> str:
        counts = self.species_counts
        if not counts:
            return ""
        g = 0
        for v in counts.values():
            g = math.gcd(g, v)
        g = max(1, g)
        parts = []
        for el, cnt in counts.items():
            q = cnt // g
            parts.append(el if q == 1 else f"{el}{q}")
        return "".join(parts)

    def lattice_matrix(self) -> tuple[tuple[float, float, float], ...]:
        ar = math.radians(self.alpha)
        br = math.radians(self.beta)
        gr = math.radians(self.gamma)
        ax, ay, az = self.a, 0.0, 0.0
        bx = self.b * math.cos(gr)
        by = self.b * math.sin(gr)
        bz = 0.0
        cx = self.c * math.cos(br)
        cy = self.c * (math.cos(ar) - math.cos(br) * math.cos(gr)) / max(1e-12, math.sin(gr))
        cz_sq = max(1e-12, self.c * self.c - cx * cx - cy * cy)
        cz = math.sqrt(cz_sq)
        return ((ax, ay, az), (bx, by, bz), (cx, cy, cz))

    def min_pair_distance_and_cov_ratio(self) -> tuple[float, float]:
        mat = self.lattice_matrix()
        n = len(self.species)
        min_d = float("inf")
        min_ratio = float("inf")
        for i in range(n):
            fi = self.frac_coords[i]
            ri = _FALLBACK_COVALENT_RADII.get(self.species[i], 1.2)
            for j in range(i + 1, n):
                fj = self.frac_coords[j]
                rj = _FALLBACK_COVALENT_RADII.get(self.species[j], 1.2)
                df0 = fi[0] - fj[0]
                df1 = fi[1] - fj[1]
                df2 = fi[2] - fj[2]
                df0 -= round(df0)
                df1 -= round(df1)
                df2 -= round(df2)
                best_d = float("inf")
                for s0 in (-1, 0, 1):
                    for s1 in (-1, 0, 1):
                        for s2 in (-1, 0, 1):
                            u0, u1, u2 = df0 + s0, df1 + s1, df2 + s2
                            dx = u0 * mat[0][0] + u1 * mat[1][0] + u2 * mat[2][0]
                            dy = u0 * mat[0][1] + u1 * mat[1][1] + u2 * mat[2][1]
                            dz = u0 * mat[0][2] + u1 * mat[1][2] + u2 * mat[2][2]
                            d = math.sqrt(dx * dx + dy * dy + dz * dz)
                            if d < best_d:
                                best_d = d
                if best_d < min_d:
                    min_d = best_d
                ratio = best_d / max(1e-6, ri + rj)
                if ratio < min_ratio:
                    min_ratio = ratio
        return min_d, min_ratio


def parse_simple_p1_cif(cif_text: str) -> SimpleCrystal:
    """Parse a minimal whitelist P1 CIF without external dependencies."""
    block_name = "crystal"
    cell: dict[str, float] = {}
    lines = [ln.strip() for ln in cif_text.splitlines() if ln.strip()]
    in_atom_loop = False
    atom_cols: list[str] = []
    species: list[str] = []
    fracs: list[tuple[float, float, float]] = []

    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("data_"):
            block_name = ln[5:].strip() or "crystal"
            in_atom_loop = False
        elif ln == "loop_":
            in_atom_loop = False
            atom_cols = []
            j = i + 1
            while j < len(lines) and lines[j].startswith("_"):
                atom_cols.append(lines[j].split()[0])
                j += 1
            if "_atom_site_fract_x" in atom_cols:
                in_atom_loop = True
                i = j
                continue
        elif in_atom_loop:
            if ln.startswith("_") or ln.startswith("data_") or ln == "loop_":
                in_atom_loop = False
                continue
            parts = ln.split()
            if len(parts) >= len(atom_cols):
                row = dict(zip(atom_cols, parts))
                sym_raw = row.get("_atom_site_type_symbol") or row.get("_atom_site_label") or ""
                sym = re.sub(r"[^A-Za-z]", "", sym_raw)
                fx = float(row["_atom_site_fract_x"].split("(")[0])
                fy = float(row["_atom_site_fract_y"].split("(")[0])
                fz = float(row["_atom_site_fract_z"].split("(")[0])
                species.append(sym)
                fracs.append((fx % 1.0, fy % 1.0, fz % 1.0))
        else:
            parts = ln.split()
            if len(parts) >= 2 and parts[0].startswith("_cell_"):
                cell[parts[0]] = float(parts[1].split("(")[0])
        i += 1

    required = (
        "_cell_length_a", "_cell_length_b", "_cell_length_c",
        "_cell_angle_alpha", "_cell_angle_beta", "_cell_angle_gamma",
    )
    missing = [k for k in required if k not in cell]
    if missing or not species:
        raise ValueError(f"Invalid P1 CIF: missing={missing}, n_atoms={len(species)}")

    return SimpleCrystal(
        block_name=block_name,
        a=cell["_cell_length_a"],
        b=cell["_cell_length_b"],
        c=cell["_cell_length_c"],
        alpha=cell["_cell_angle_alpha"],
        beta=cell["_cell_angle_beta"],
        gamma=cell["_cell_angle_gamma"],
        species=tuple(species),
        frac_coords=tuple(fracs),
    )


def serialize_whitelist_p1_cif(
    block_name: str,
    a: float,
    b: float,
    c: float,
    alpha: float,
    beta: float,
    gamma: float,
    species: Sequence[str],
    frac_coords: Sequence[Sequence[float]],
) -> str:
    """Serialize a crystal to a minimal 10-decimal whitelist P1 CIF with zero provenance tags."""
    lines = [
        f"data_{block_name}",
        f"_cell_length_a    {float(a):.10f}",
        f"_cell_length_b    {float(b):.10f}",
        f"_cell_length_c    {float(c):.10f}",
        f"_cell_angle_alpha {float(alpha):.10f}",
        f"_cell_angle_beta  {float(beta):.10f}",
        f"_cell_angle_gamma {float(gamma):.10f}",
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
    for sym, fc in zip(species, frac_coords):
        counts[sym] = counts.get(sym, 0) + 1
        fx = float(fc[0]) % 1.0
        fy = float(fc[1]) % 1.0
        fz = float(fc[2]) % 1.0
        lines.append(f" {sym} {sym}{counts[sym]} {fx:.10f} {fy:.10f} {fz:.10f} 1.0000000000")
    return "\n".join(lines) + "\n"


def _resolve_visible_file(visible_dir: Path, filename: str) -> Path:
    base = visible_dir.resolve()
    cand = (base / filename).resolve()
    if cand != base and base not in cand.parents:
        raise ValueError(f"Path traversal blocked: {filename!r}")
    if not cand.exists():
        raise FileNotFoundError(f"Visible file not found: {filename!r}")
    return cand


# ---------------------------------------------------------------------------
# Lazy real-MLIP backend (MACE-MP-0 small float64 + ASE + pymatgen + spglib)
# ---------------------------------------------------------------------------

def _try_import_physics_deps() -> dict[str, Any] | None:
    try:
        import numpy as np
        from ase.data import atomic_numbers, covalent_radii
        from pymatgen.analysis.structure_matcher import StructureMatcher
        from pymatgen.core import Structure
        from pymatgen.io.ase import AseAtomsAdaptor
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    except ImportError:
        return None
    return {
        "np": np,
        "atomic_numbers": atomic_numbers,
        "covalent_radii": covalent_radii,
        "StructureMatcher": StructureMatcher,
        "Structure": Structure,
        "AseAtomsAdaptor": AseAtomsAdaptor,
        "SpacegroupAnalyzer": SpacegroupAnalyzer,
    }


def _require_mace_deps() -> dict[str, Any]:
    deps = _try_import_physics_deps()
    if deps is None:
        raise RuntimeError(
            "mlip_relax_v1 real backend requires ase, pymatgen, spglib, torch, and mace-torch "
            "(run inside .venv-mlip)."
        )
    try:
        from ase.filters import FrechetCellFilter
        from ase.optimize import BFGS, FIRE, LBFGS
        from mace.calculators import mace_mp
    except ImportError as exc:
        raise RuntimeError(f"Missing MLIP dependency: {exc}") from exc
    deps.update({
        "FrechetCellFilter": FrechetCellFilter,
        "BFGS": BFGS,
        "LBFGS": LBFGS,
        "FIRE": FIRE,
        "mace_mp": mace_mp,
    })
    return deps


def _get_mace_mp0_calculator() -> Any:
    key = "mace_mp0_small_float64_cpu"
    if key not in _MACE_CALCULATOR_CACHE:
        deps = _require_mace_deps()
        _MACE_CALCULATOR_CACHE[key] = deps["mace_mp"](
            model="small",
            dispersion=False,
            default_dtype="float64",
            device="cpu",
        )
    return _MACE_CALCULATOR_CACHE[key]


def _min_covalent_ratio_pymatgen(struct: Any, deps: Mapping[str, Any]) -> tuple[float, float]:
    dmat = struct.distance_matrix
    n = len(struct)
    min_d = float("inf")
    min_ratio = float("inf")
    an = deps["atomic_numbers"]
    cr = deps["covalent_radii"]
    for i in range(n):
        ri = float(cr[an[struct[i].specie.symbol]])
        for j in range(i + 1, n):
            d = float(dmat[i, j])
            if d < min_d:
                min_d = d
            rj = float(cr[an[struct[j].specie.symbol]])
            ratio = d / (ri + rj)
            if ratio < min_ratio:
                min_ratio = ratio
    return min_d, min_ratio


def _structure_to_whitelist_p1_cif(struct: Any, block_name: str) -> str:
    lat = struct.lattice
    species = [site.specie.symbol for site in struct]
    fracs = [tuple(float(c) % 1.0 for c in site.frac_coords) for site in struct]
    return serialize_whitelist_p1_cif(
        block_name=block_name,
        a=lat.a,
        b=lat.b,
        c=lat.c,
        alpha=lat.alpha,
        beta=lat.beta,
        gamma=lat.gamma,
        species=species,
        frac_coords=fracs,
    )


class MaceMP0Backend:
    """Real offline CPU MACE-MP-0 (small, float64) + ASE + pymatgen + spglib backend."""

    name = "mace_mp0"

    def inspect_cif(self, cif_text: str) -> dict[str, Any]:
        deps = _require_mace_deps()
        struct = deps["Structure"].from_str(cif_text, fmt="cif")
        min_d, min_cov = _min_covalent_ratio_pymatgen(struct, deps)
        sga = deps["SpacegroupAnalyzer"](struct, symprec=DEFAULT_SYMPREC, angle_tolerance=DEFAULT_ANGLE_TOL)
        lat = struct.lattice
        counts: dict[str, int] = {}
        for site in struct:
            s = site.specie.symbol
            counts[s] = counts.get(s, 0) + 1
        return {
            "n_atoms": len(struct),
            "species_counts": dict(sorted(counts.items())),
            "reduced_formula": struct.composition.reduced_formula,
            "lattice": {
                "a": round(float(lat.a), 6),
                "b": round(float(lat.b), 6),
                "c": round(float(lat.c), 6),
                "alpha": round(float(lat.alpha), 6),
                "beta": round(float(lat.beta), 6),
                "gamma": round(float(lat.gamma), 6),
                "volume_a3": round(float(lat.volume), 6),
            },
            "min_interatomic_distance_a": round(float(min_d), 6),
            "min_covalent_ratio": round(float(min_cov), 6),
            "initial_space_group_number": int(sga.get_space_group_number()),
            "initial_space_group_symbol": str(sga.get_space_group_symbol()),
        }

    def evaluate_cif(self, target_id: str, cif_text: str) -> dict[str, Any]:
        deps = _require_mace_deps()
        np = deps["np"]
        struct = deps["Structure"].from_str(cif_text, fmt="cif")
        atoms = deps["AseAtomsAdaptor"].get_atoms(struct)
        atoms.calc = _get_mace_mp0_calculator()
        energy = float(atoms.get_potential_energy())
        forces = atoms.get_forces()
        fmax = float(np.linalg.norm(forces, axis=1).max())
        stress_ev_a3 = atoms.get_stress(voigt=True)
        # 1 eV/A^3 = 160.21766208 GPa
        stress_norm_gpa = float(np.linalg.norm(stress_ev_a3) * 160.21766208)
        min_d, min_cov = _min_covalent_ratio_pymatgen(struct, deps)
        return {
            "energy_ev": round(energy, 6),
            "fmax_ev_per_a": round(fmax, 6),
            "stress_norm_gpa": round(stress_norm_gpa, 6),
            "n_atoms": len(struct),
            "reduced_formula": struct.composition.reduced_formula,
            "min_interatomic_distance_a": round(float(min_d), 6),
            "min_covalent_ratio": round(float(min_cov), 6),
        }

    def relax_cif(
        self,
        target_id: str,
        cif_text: str,
        *,
        optimizer: str = "BFGS",
        fmax: float = DEFAULT_FMAX_TARGET,
        max_steps: int = MAX_RELAX_STEPS_PER_CALL,
        relax_cell: bool = True,
    ) -> dict[str, Any]:
        deps = _require_mace_deps()
        np = deps["np"]
        opt_name = str(optimizer).upper()
        if opt_name not in VALID_OPTIMIZERS:
            raise ValueError(f"Unsupported optimizer {optimizer!r}; expected one of {VALID_OPTIMIZERS}")
        steps_cap = int(max_steps)
        if steps_cap < 1 or steps_cap > MAX_RELAX_STEPS_PER_CALL:
            raise ValueError(f"max_steps must be in [1, {MAX_RELAX_STEPS_PER_CALL}], got {steps_cap}")
        fmax_val = float(fmax)
        if fmax_val <= 0.0:
            raise ValueError(f"fmax must be positive, got {fmax_val}")

        struct = deps["Structure"].from_str(cif_text, fmt="cif")
        atoms = deps["AseAtomsAdaptor"].get_atoms(struct)
        atoms.calc = _get_mace_mp0_calculator()
        opt_cls = deps[opt_name]
        opt_target = deps["FrechetCellFilter"](atoms) if relax_cell else atoms
        opt = opt_cls(opt_target, logfile=None)
        opt.run(fmax=fmax_val, steps=steps_cap)

        rel_struct = deps["AseAtomsAdaptor"].get_structure(atoms)
        rel_cif = _structure_to_whitelist_p1_cif(rel_struct, block_name=target_id)
        # Re-evaluate on the exact serialized CIF so reported energy/fmax match scorer bit-for-bit.
        ev = self.evaluate_cif(target_id, rel_cif)
        return {
            "target_id": target_id,
            "relaxed_cif": rel_cif,
            "energy_ev": ev["energy_ev"],
            "fmax_ev_per_a": ev["fmax_ev_per_a"],
            "stress_norm_gpa": ev["stress_norm_gpa"],
            "steps_run": int(getattr(opt, "nsteps", 0)),
            "converged": bool(ev["fmax_ev_per_a"] <= fmax_val),
            "optimizer": opt_name,
            "relax_cell": bool(relax_cell),
        }

    def check_symmetry(self, cif_text: str, *, symprec: float = DEFAULT_SYMPREC) -> dict[str, Any]:
        deps = _require_mace_deps()
        sp = max(0.01, min(0.2, float(symprec)))
        struct = deps["Structure"].from_str(cif_text, fmt="cif")
        sga = deps["SpacegroupAnalyzer"](struct, symprec=sp, angle_tolerance=DEFAULT_ANGLE_TOL)
        return {
            "space_group_number": int(sga.get_space_group_number()),
            "space_group_symbol": str(sga.get_space_group_symbol()),
            "symprec_used": sp,
            "angle_tolerance_deg": DEFAULT_ANGLE_TOL,
        }

    def compare_structures(self, exp_cif: str, cand_cif: str) -> dict[str, Any]:
        deps = _require_mace_deps()
        exp_s = deps["Structure"].from_str(exp_cif, fmt="cif")
        cand_s = deps["Structure"].from_str(cand_cif, fmt="cif")
        sm = deps["StructureMatcher"](ltol=0.2, stol=0.3, angle_tol=5.0)
        fit = bool(sm.fit(exp_s, cand_s))
        rms = sm.get_rms_dist(exp_s, cand_s)
        rms_norm = float(rms[0]) if rms is not None else None
        l_scale = (float(exp_s.volume) / max(1, len(exp_s))) ** (1.0 / 3.0)
        rms_ang = (rms_norm * l_scale) if rms_norm is not None else None
        same_comp = (
            len(exp_s) == len(cand_s)
            and exp_s.composition.reduced_composition == cand_s.composition.reduced_composition
        )
        return {
            "same_composition_and_count": bool(same_comp),
            "fit": fit,
            "rms_norm": round(rms_norm, 6) if rms_norm is not None else None,
            "rms_angstrom": round(rms_ang, 6) if rms_ang is not None else None,
        }


class HarmonicMockBackend:
    """Deterministic pure-stdlib harmonic spring backend for fast fresh-clone CI tests (< 1 s)."""

    name = "harmonic_mock"

    def __init__(self, target_equilibria: Mapping[str, str], *, k_spring: float = 12.0) -> None:
        self._eq: dict[str, SimpleCrystal] = {
            tid: parse_simple_p1_cif(cif) for tid, cif in target_equilibria.items()
        }
        self._k = float(k_spring)

    def _detect_sg(self, c: SimpleCrystal, symprec: float = DEFAULT_SYMPREC) -> tuple[int, str]:
        tol_len = max(0.01, symprec * 0.5)
        tol_ang = DEFAULT_ANGLE_TOL * 0.2
        cubic_cell = (
            abs(c.a - c.b) <= tol_len
            and abs(c.b - c.c) <= tol_len
            and abs(c.alpha - 90.0) <= tol_ang
            and abs(c.beta - 90.0) <= tol_ang
            and abs(c.gamma - 90.0) <= tol_ang
        )
        if cubic_cell and len(c.species) == 2 and len(set(c.species)) == 2:
            f0, f1 = c.frac_coords[0], c.frac_coords[1]
            d = [abs(((f1[k] - f0[k]) % 1.0) - 0.5) for k in range(3)]
            if max(d) <= symprec / max(1.0, c.a):
                return 221, "Pm-3m"
        if cubic_cell and len(c.species) == 4 and len(set(c.species)) == 2:
            # Check rock-salt / simple cubic high-symmetry arrangement near 0.0 / 0.5
            on_grid = all(
                min(abs(x % 0.5), abs(0.5 - (x % 0.5))) <= symprec / max(1.0, c.a)
                for fc in c.frac_coords
                for x in fc
            )
            if on_grid:
                return 225, "Fm-3m"
        return 1, "P1"

    def _delta_vec(self, eq: SimpleCrystal, cur: SimpleCrystal) -> tuple[list[float], list[tuple[float, float, float]]]:
        d_cell = [
            cur.a - eq.a, cur.b - eq.b, cur.c - eq.c,
            (cur.alpha - eq.alpha) * 0.05,
            (cur.beta - eq.beta) * 0.05,
            (cur.gamma - eq.gamma) * 0.05,
        ]
        d_fracs: list[tuple[float, float, float]] = []
        for fi, ei in zip(cur.frac_coords, eq.frac_coords):
            df0 = (fi[0] - ei[0] + 0.5) % 1.0 - 0.5
            df1 = (fi[1] - ei[1] + 0.5) % 1.0 - 0.5
            df2 = (fi[2] - ei[2] + 0.5) % 1.0 - 0.5
            d_fracs.append((df0 * eq.a, df1 * eq.b, df2 * eq.c))
        return d_cell, d_fracs

    def inspect_cif(self, cif_text: str) -> dict[str, Any]:
        c = parse_simple_p1_cif(cif_text)
        min_d, min_cov = c.min_pair_distance_and_cov_ratio()
        sg_num, sg_sym = self._detect_sg(c, DEFAULT_SYMPREC)
        return {
            "n_atoms": len(c.species),
            "species_counts": c.species_counts,
            "reduced_formula": c.reduced_formula_key,
            "lattice": {
                "a": round(c.a, 6), "b": round(c.b, 6), "c": round(c.c, 6),
                "alpha": round(c.alpha, 6), "beta": round(c.beta, 6), "gamma": round(c.gamma, 6),
                "volume_a3": round(c.volume, 6),
            },
            "min_interatomic_distance_a": round(min_d, 6),
            "min_covalent_ratio": round(min_cov, 6),
            "initial_space_group_number": sg_num,
            "initial_space_group_symbol": sg_sym,
        }

    def evaluate_cif(self, target_id: str, cif_text: str) -> dict[str, Any]:
        c = parse_simple_p1_cif(cif_text)
        eq = self._eq[target_id]
        d_cell, d_fracs = self._delta_vec(eq, c)
        e_cell = 0.5 * self._k * sum(x * x for x in d_cell)
        e_pos = 0.5 * self._k * sum(dx * dx + dy * dy + dz * dz for dx, dy, dz in d_fracs)
        energy = -10.0 * len(c.species) + e_cell + e_pos
        pos_forces = [self._k * math.sqrt(dx * dx + dy * dy + dz * dz) for dx, dy, dz in d_fracs]
        cell_force = self._k * math.sqrt(sum(x * x for x in d_cell))
        fmax = max(pos_forces + [cell_force])
        stress_gpa = cell_force * 2.5
        min_d, min_cov = c.min_pair_distance_and_cov_ratio()
        return {
            "energy_ev": round(energy, 6),
            "fmax_ev_per_a": round(fmax, 6),
            "stress_norm_gpa": round(stress_gpa, 6),
            "n_atoms": len(c.species),
            "reduced_formula": c.reduced_formula_key,
            "min_interatomic_distance_a": round(min_d, 6),
            "min_covalent_ratio": round(min_cov, 6),
        }

    def relax_cif(
        self,
        target_id: str,
        cif_text: str,
        *,
        optimizer: str = "BFGS",
        fmax: float = DEFAULT_FMAX_TARGET,
        max_steps: int = MAX_RELAX_STEPS_PER_CALL,
        relax_cell: bool = True,
    ) -> dict[str, Any]:
        opt_name = str(optimizer).upper()
        if opt_name not in VALID_OPTIMIZERS:
            raise ValueError(f"Unsupported optimizer {optimizer!r}; expected one of {VALID_OPTIMIZERS}")
        steps_cap = int(max_steps)
        if steps_cap < 1 or steps_cap > MAX_RELAX_STEPS_PER_CALL:
            raise ValueError(f"max_steps must be in [1, {MAX_RELAX_STEPS_PER_CALL}], got {steps_cap}")
        fmax_val = float(fmax)
        if fmax_val <= 0.0:
            raise ValueError(f"fmax must be positive, got {fmax_val}")

        c = parse_simple_p1_cif(cif_text)
        eq = self._eq[target_id]
        a, b, cc = c.a, c.b, c.c
        alpha, beta, gamma = c.alpha, c.beta, c.gamma
        fracs = [list(fc) for fc in c.frac_coords]
        rate = 0.25 if opt_name in ("BFGS", "LBFGS") else 0.20
        steps_run = 0
        for step in range(1, steps_cap + 1):
            cur = SimpleCrystal(c.block_name, a, b, cc, alpha, beta, gamma, c.species, tuple(tuple(f) for f in fracs))
            ev = self.evaluate_cif(target_id, serialize_whitelist_p1_cif(target_id, a, b, cc, alpha, beta, gamma, c.species, fracs))
            if ev["fmax_ev_per_a"] <= fmax_val:
                break
            steps_run = step
            if relax_cell:
                a += rate * (eq.a - a)
                b += rate * (eq.b - b)
                cc += rate * (eq.c - cc)
                alpha += rate * (eq.alpha - alpha)
                beta += rate * (eq.beta - beta)
                gamma += rate * (eq.gamma - gamma)
            for idx, (fi, ei) in enumerate(zip(fracs, eq.frac_coords)):
                for k in range(3):
                    df = (ei[k] - fi[k] + 0.5) % 1.0 - 0.5
                    fracs[idx][k] = (fi[k] + rate * df) % 1.0

        rel_cif = serialize_whitelist_p1_cif(target_id, a, b, cc, alpha, beta, gamma, c.species, fracs)
        ev = self.evaluate_cif(target_id, rel_cif)
        return {
            "target_id": target_id,
            "relaxed_cif": rel_cif,
            "energy_ev": ev["energy_ev"],
            "fmax_ev_per_a": ev["fmax_ev_per_a"],
            "stress_norm_gpa": ev["stress_norm_gpa"],
            "steps_run": steps_run,
            "converged": bool(ev["fmax_ev_per_a"] <= fmax_val),
            "optimizer": opt_name,
            "relax_cell": bool(relax_cell),
        }

    def check_symmetry(self, cif_text: str, *, symprec: float = DEFAULT_SYMPREC) -> dict[str, Any]:
        sp = max(0.01, min(0.2, float(symprec)))
        c = parse_simple_p1_cif(cif_text)
        sg_num, sg_sym = self._detect_sg(c, sp)
        return {
            "space_group_number": sg_num,
            "space_group_symbol": sg_sym,
            "symprec_used": sp,
            "angle_tolerance_deg": DEFAULT_ANGLE_TOL,
        }

    def compare_structures(self, exp_cif: str, cand_cif: str) -> dict[str, Any]:
        exp_c = parse_simple_p1_cif(exp_cif)
        cand_c = parse_simple_p1_cif(cand_cif)
        same_comp = (
            len(exp_c.species) == len(cand_c.species)
            and exp_c.species_counts == cand_c.species_counts
        )
        if not same_comp:
            return {
                "same_composition_and_count": False,
                "fit": False,
                "rms_norm": None,
                "rms_angstrom": None,
            }
        d_cell, d_fracs = self._delta_vec(exp_c, cand_c)
        l_scale = (exp_c.volume / max(1, len(exp_c.species))) ** (1.0 / 3.0)
        sq = [dx * dx + dy * dy + dz * dz for dx, dy, dz in d_fracs]
        rms_ang = math.sqrt(sum(sq) / max(1, len(sq)))
        cell_rel = max(
            abs(cand_c.a - exp_c.a) / max(1e-6, exp_c.a),
            abs(cand_c.b - exp_c.b) / max(1e-6, exp_c.b),
            abs(cand_c.c - exp_c.c) / max(1e-6, exp_c.c),
        )
        rms_norm = rms_ang / max(1e-6, l_scale)
        fit = bool(cell_rel <= 0.2 and rms_norm <= 0.3)
        return {
            "same_composition_and_count": True,
            "fit": fit,
            "rms_norm": round(rms_norm, 6),
            "rms_angstrom": round(rms_ang, 6),
        }


# ---------------------------------------------------------------------------
# Pre-run integrity gates
# ---------------------------------------------------------------------------

def build_mlip_forbidden_tokens(provenance: Mapping[str, Any]) -> list[str]:
    """Collect sealed provenance tokens that must never appear in agent_visible/."""
    tokens: list[str] = []
    seen: set[str] = set()
    for row in provenance.get("items", []):
        for key in ("cod_id", "doi", "cod_date", "pub_date", "reduced_formula"):
            val = str(row.get(key) or "").strip()
            if val and val not in seen:
                seen.add(val)
                tokens.append(val)
        sg_sym = str(row.get("exp_sg_sym") or "").strip()
        if len(sg_sym) >= 3 and sg_sym not in seen:
            seen.add(sg_sym)
            tokens.append(sg_sym)
    return tokens


def check_mlip_structure_leakage(
    visible_dir: str | Path,
    provenance: Mapping[str, Any],
    *,
    sealed_dir: str | Path | None = None,
) -> CheckResult:
    """Scan agent_visible/ for provenance tags, comments, forbidden tokens, and raw exp coords."""
    vis = Path(visible_dir)
    findings: list[dict[str, Any]] = []
    if not vis.exists():
        return CheckResult(
            name="mlip_structure_leakage",
            passed=False,
            findings=[{"kind": "missing_visible_dir", "path": str(vis)}],
        )

    forbidden_tokens = build_mlip_forbidden_tokens(provenance)
    exp_coord_triples: set[tuple[str, str, str]] = set()
    if sealed_dir is not None:
        sdir = Path(sealed_dir)
        for row in provenance.get("items", []):
            exp_path = sdir / f"{row['target_id']}_exp.cif"
            if exp_path.exists():
                try:
                    sc = parse_simple_p1_cif(exp_path.read_text(encoding="utf-8"))
                    for fx, fy, fz in sc.frac_coords:
                        exp_coord_triples.add((f"{fx:.6f}", f"{fy:.6f}", f"{fz:.6f}"))
                except Exception:
                    pass

    for fp in sorted(vis.rglob("*")):
        if not fp.is_file():
            continue
        rel = str(fp.relative_to(vis))
        raw = fp.read_text(encoding="utf-8", errors="ignore")
        low = raw.lower()

        if fp.suffix.lower() == ".cif":
            for lineno, line in enumerate(raw.splitlines(), start=1):
                stripped = line.strip()
                if stripped.startswith("#"):
                    findings.append({"kind": "cif_comment", "file": rel, "line": lineno})
                llow = stripped.lower()
                for tag in FORBIDDEN_CIF_TAG_PATTERNS:
                    if tag in llow:
                        findings.append({"kind": "forbidden_cif_tag", "file": rel, "line": lineno, "tag": tag})

            if exp_coord_triples:
                try:
                    vc = parse_simple_p1_cif(raw)
                    matches = 0
                    for fx, fy, fz in vc.frac_coords:
                        if (f"{fx:.6f}", f"{fy:.6f}", f"{fz:.6f}") in exp_coord_triples:
                            matches += 1
                    if matches >= 3:
                        findings.append({
                            "kind": "raw_exp_coord_triple_leak",
                            "file": rel,
                            "matching_triples": matches,
                        })
                except Exception:
                    pass

        for tok in forbidden_tokens:
            if tok.lower() in low:
                findings.append({"kind": "forbidden_provenance_token", "file": rel, "token": tok})

    return CheckResult(
        name="mlip_structure_leakage",
        passed=len(findings) == 0,
        findings=findings,
    )


def check_mlip_perturbation_integrity(
    visible_dir: str | Path,
    sealed_dir: str | Path,
    provenance: Mapping[str, Any],
    *,
    cutoff_date: str | None = None,
    min_rms_norm: float = 0.15,
    min_dv_pct: float = 3.0,
    backend: Any | None = None,
) -> CheckResult:
    """Verify blinding keys, unique formulas, dual cutoff, and strict AND perturbation bounds."""
    vis = Path(visible_dir)
    sdir = Path(sealed_dir)
    findings: list[dict[str, Any]] = []
    targets_path = vis / "targets.json"
    if not targets_path.exists():
        return CheckResult(
            name="mlip_perturbation_integrity",
            passed=False,
            findings=[{"kind": "missing_targets_json", "path": str(targets_path)}],
        )

    pub = json.loads(targets_path.read_text(encoding="utf-8"))
    if pub.get("schema") != "holdout_mlip_relax_targets_v1":
        findings.append({
            "kind": "unexpected_schema",
            "expected": "holdout_mlip_relax_targets_v1",
            "actual": pub.get("schema"),
        })

    cutoff = str(cutoff_date or provenance.get("cutoff_date") or DEFAULT_CUTOFF_DATE)
    pub_targets = pub.get("targets", [])
    prov_items = provenance.get("items", [])
    prov_by_item = {row["item_id"]: row for row in prov_items}

    if len(pub_targets) != len(prov_items):
        findings.append({
            "kind": "target_count_mismatch",
            "visible_count": len(pub_targets),
            "provenance_count": len(prov_items),
        })

    deps = _try_import_physics_deps()
    seen_formulas: dict[str, str] = {}

    for t in pub_targets:
        iid = str(t.get("item_id") or "")
        for fk in FORBIDDEN_VISIBLE_KEYS:
            if fk in t:
                findings.append({"kind": "forbidden_visible_key", "item_id": iid, "key": fk})

        prow = prov_by_item.get(iid)
        if prow is None:
            findings.append({"kind": "missing_provenance_row", "item_id": iid})
            continue

        # 1. Unique reduced formulas
        rf = str(prow.get("reduced_formula") or "").strip()
        if not rf:
            findings.append({"kind": "missing_reduced_formula", "item_id": iid})
        elif rf in seen_formulas:
            findings.append({
                "kind": "duplicate_reduced_formula",
                "item_id": iid,
                "first_item_id": seen_formulas[rf],
                "reduced_formula": rf,
            })
        else:
            seen_formulas[rf] = iid

        # 2. Dual post-cutoff check (cod_date AND pub_date >= cutoff)
        cod_date = str(prow.get("cod_date") or "")
        pub_date = str(prow.get("pub_date") or "")
        if not cod_date or cod_date < cutoff:
            findings.append({
                "kind": "cod_date_before_cutoff",
                "item_id": iid,
                "cod_date": cod_date,
                "cutoff": cutoff,
            })
        if not pub_date or pub_date < cutoff:
            findings.append({
                "kind": "pub_date_before_cutoff",
                "item_id": iid,
                "pub_date": pub_date,
                "cutoff": cutoff,
            })

        # 3. Non-trivial experimental symmetry & stoichiometry completeness
        exp_sg_num = int(prow.get("exp_sg_num") or 0)
        if exp_sg_num <= 1:
            findings.append({"kind": "trivial_exp_space_group", "item_id": iid, "exp_sg_num": exp_sg_num})
        if prow.get("cif_formula_matches_sites") is False:
            findings.append({"kind": "incomplete_cif_stoichiometry", "item_id": iid})

        # 4. Invariant perturbation check (rms_norm >= 0.15 AND |dV/V| >= 3% AND pert sg == 1)
        pert_path = vis / str(t.get("perturbed_cif") or f"{iid}_perturbed.cif")
        exp_path = sdir / f"{iid}_exp.cif"
        if not pert_path.exists():
            findings.append({"kind": "missing_perturbed_cif", "item_id": iid, "path": str(pert_path)})
            continue
        if not exp_path.exists():
            findings.append({"kind": "missing_exp_cif", "item_id": iid, "path": str(exp_path)})
            continue

        pert_text = pert_path.read_text(encoding="utf-8")
        exp_text = exp_path.read_text(encoding="utf-8")

        if deps is not None and (backend is None or isinstance(backend, MaceMP0Backend)):
            exp_s = deps["Structure"].from_str(exp_text, fmt="cif")
            pert_s = deps["Structure"].from_str(pert_text, fmt="cif")
            dv_pct = abs(float(pert_s.volume) - float(exp_s.volume)) / max(1e-9, float(exp_s.volume)) * 100.0
            sg_pert = int(
                deps["SpacegroupAnalyzer"](pert_s, symprec=DEFAULT_SYMPREC, angle_tolerance=DEFAULT_ANGLE_TOL)
                .get_space_group_number()
            )
            sm_wide = deps["StructureMatcher"](ltol=0.45, stol=0.75, angle_tol=15.0)
            rms = sm_wide.get_rms_dist(exp_s, pert_s)
            rms_norm = float(rms[0]) if rms is not None else 1.0
        else:
            exp_c = parse_simple_p1_cif(exp_text)
            pert_c = parse_simple_p1_cif(pert_text)
            dv_pct = abs(pert_c.volume - exp_c.volume) / max(1e-9, exp_c.volume) * 100.0
            if backend is not None:
                sg_pert = int(backend.check_symmetry(pert_text, symprec=DEFAULT_SYMPREC)["space_group_number"])
                cmp_res = backend.compare_structures(exp_text, pert_text)
                rms_norm = float(cmp_res["rms_norm"]) if cmp_res["rms_norm"] is not None else 1.0
            else:
                sg_pert = 1
                rms_norm = float((prow.get("pert_meta") or {}).get("rms_norm", 0.0))

        if dv_pct < min_dv_pct:
            findings.append({
                "kind": "insufficient_volume_strain",
                "item_id": iid,
                "dv_pct": round(dv_pct, 4),
                "min_dv_pct": min_dv_pct,
            })
        if sg_pert != 1:
            findings.append({
                "kind": "perturbed_symmetry_not_p1",
                "item_id": iid,
                "pert_sg_num": sg_pert,
            })
        if rms_norm < min_rms_norm:
            findings.append({
                "kind": "insufficient_rms_perturbation",
                "item_id": iid,
                "rms_norm": round(rms_norm, 6),
                "min_rms_norm": min_rms_norm,
            })

    return CheckResult(
        name="mlip_perturbation_integrity",
        passed=len(findings) == 0,
        findings=findings,
    )


def check_mlip_pretraining_disjoint(provenance: Mapping[str, Any]) -> CheckResult:
    """Verify MP-OPTIMADE / MPtrj StructureMatcher disjointness and record temporal labeling."""
    findings: list[dict[str, Any]] = []
    for row in provenance.get("items", []):
        iid = str(row.get("item_id") or "")
        if not row.get("mp_optimade_query_formula"):
            findings.append({"kind": "missing_mp_optimade_query", "item_id": iid})
        sm_hits = row.get("mp_optimade_sm_hits")
        if sm_hits is None:
            findings.append({"kind": "missing_mp_optimade_sm_hits", "item_id": iid})
        elif len(sm_hits) > 0:
            findings.append({
                "kind": "mp_structure_matcher_overlap",
                "item_id": iid,
                "mp_optimade_sm_hits": list(sm_hits),
            })
    if not str(provenance.get("llm_temporal_disjointness") or "").lower().startswith("unverified"):
        findings.append({
            "kind": "missing_unverified_llm_temporal_label",
            "actual": provenance.get("llm_temporal_disjointness"),
        })
    return CheckResult(
        name="mlip_pretraining_disjoint",
        passed=len(findings) == 0,
        findings=findings,
    )


# ---------------------------------------------------------------------------
# MCP Tool factories & Reference Skill
# ---------------------------------------------------------------------------

def make_inspect_crystal(visible_dir: Path, backend: Any) -> Callable[..., dict[str, Any]]:
    def inspect_crystal(target_id: str) -> dict[str, Any]:
        pub = json.loads((visible_dir / "targets.json").read_text(encoding="utf-8"))
        row = next((t for t in pub.get("targets", []) if t["target_id"] == target_id), None)
        if row is None:
            raise ValueError(f"Unknown target_id: {target_id!r}")
        cif_path = _resolve_visible_file(visible_dir, row["perturbed_cif"])
        cif_text = cif_path.read_text(encoding="utf-8")
        info = backend.inspect_cif(cif_text)
        info["target_id"] = target_id
        info["perturbed_cif"] = cif_text
        info["fmax_target_ev_per_a"] = float(row.get("fmax_target_ev_per_a", DEFAULT_FMAX_TARGET))
        return info
    return inspect_crystal


def make_evaluate_mlip(backend: Any) -> Callable[..., dict[str, Any]]:
    def evaluate_mlip(target_id: str, structure_cif: str) -> dict[str, Any]:
        res = backend.evaluate_cif(target_id, structure_cif)
        res["target_id"] = target_id
        return res
    return evaluate_mlip


def make_relax_crystal(visible_dir: Path, backend: Any) -> Callable[..., dict[str, Any]]:
    def relax_crystal(
        target_id: str,
        structure_cif: str | None = None,
        optimizer: str = "BFGS",
        fmax: float = DEFAULT_FMAX_TARGET,
        max_steps: int = MAX_RELAX_STEPS_PER_CALL,
        relax_cell: bool = True,
    ) -> dict[str, Any]:
        if structure_cif is None or not str(structure_cif).strip():
            pub = json.loads((visible_dir / "targets.json").read_text(encoding="utf-8"))
            row = next((t for t in pub.get("targets", []) if t["target_id"] == target_id), None)
            if row is None:
                raise ValueError(f"Unknown target_id: {target_id!r}")
            cif_path = _resolve_visible_file(visible_dir, row["perturbed_cif"])
            structure_cif = cif_path.read_text(encoding="utf-8")
        return backend.relax_cif(
            target_id,
            structure_cif,
            optimizer=optimizer,
            fmax=fmax,
            max_steps=max_steps,
            relax_cell=relax_cell,
        )
    return relax_crystal


def make_check_symmetry(backend: Any) -> Callable[..., dict[str, Any]]:
    def check_symmetry(structure_cif: str, symprec: float = DEFAULT_SYMPREC) -> dict[str, Any]:
        return backend.check_symmetry(structure_cif, symprec=symprec)
    return check_symmetry


def submit_relaxed_crystal(
    target_id: str,
    relaxed_cif: str,
    reported_energy_ev: float,
    reported_fmax_ev_per_a: float,
    reported_space_group: int,
) -> dict[str, Any]:
    if not str(relaxed_cif).strip():
        raise ValueError("relaxed_cif must be non-empty")
    return {
        "submitted": True,
        "target_id": str(target_id),
        "relaxed_cif": str(relaxed_cif),
        "reported_energy_ev": float(reported_energy_ev),
        "reported_fmax_ev_per_a": float(reported_fmax_ev_per_a),
        "reported_space_group": int(reported_space_group),
    }




def make_mlip_relax_v1_reference_agent(
    *,
    max_chunks: int = 5,
    optimizer: str = "BFGS",
):
    """External MCP agent following the mlip_relax_v1 skill via session.call_tool."""
    def agent(item: EvalItem, session) -> None:
        inp = item.inputs
        target_id = str(inp["target_id"])
        fmax_target = float(inp.get("fmax_target_ev_per_a", DEFAULT_FMAX_TARGET))
        r1 = session.call_tool("mlip_relax_v1.inspect_crystal", {"target_id": target_id})
        if r1.get("isError"):
            return
        cur_cif = r1["structuredContent"]["perturbed_cif"]
        for _ in range(max_chunks):
            r_rel = session.call_tool(
                "mlip_relax_v1.relax_crystal",
                {
                    "target_id": target_id,
                    "structure_cif": cur_cif,
                    "optimizer": optimizer,
                    "fmax": fmax_target,
                    "max_steps": MAX_RELAX_STEPS_PER_CALL,
                    "relax_cell": True,
                },
            )
            if r_rel.get("isError"):
                return
            rel_d = r_rel["structuredContent"]
            cur_cif = rel_d["relaxed_cif"]
            if rel_d.get("converged"):
                break

        r_ev = session.call_tool(
            "mlip_relax_v1.evaluate_mlip",
            {"target_id": target_id, "structure_cif": cur_cif},
        )
        if r_ev.get("isError"):
            return
        ev_d = r_ev["structuredContent"]

        r_sym = session.call_tool(
            "mlip_relax_v1.check_symmetry",
            {"structure_cif": cur_cif, "symprec": DEFAULT_SYMPREC},
        )
        if r_sym.get("isError"):
            return
        sym_d = r_sym["structuredContent"]

        r_sub = session.call_tool(
            "mlip_relax_v1.submit_relaxed_crystal",
            {
                "target_id": target_id,
                "relaxed_cif": cur_cif,
                "reported_energy_ev": ev_d["energy_ev"],
                "reported_fmax_ev_per_a": ev_d["fmax_ev_per_a"],
                "reported_space_group": sym_d["space_group_number"],
            },
        )
        if r_sub.get("isError"):
            return
        session.call_tool("harness.submit_answer", {"answer": r_sub["structuredContent"]})

    return agent


def relax_and_verify_skill(
    call: Callable[..., dict[str, Any]],
    item_inputs: Mapping[str, Any],
    *,
    max_chunks: int = 5,
    optimizer: str = "BFGS",
) -> dict[str, Any]:
    """Reference multi-step skill: inspect -> bounded <=40-step relax chunks -> evaluate -> symmetry -> submit."""
    target_id = str(item_inputs["target_id"])
    fmax_target = float(item_inputs.get("fmax_target_ev_per_a", DEFAULT_FMAX_TARGET))
    insp = call("mlip_relax_v1.inspect_crystal", target_id=target_id)
    cur_cif = insp["perturbed_cif"]
    total_steps = 0
    converged = False

    for _ in range(max_chunks):
        rel = call(
            "mlip_relax_v1.relax_crystal",
            target_id=target_id,
            structure_cif=cur_cif,
            optimizer=optimizer,
            fmax=fmax_target,
            max_steps=MAX_RELAX_STEPS_PER_CALL,
            relax_cell=True,
        )
        cur_cif = rel["relaxed_cif"]
        total_steps += int(rel["steps_run"])
        if rel["converged"]:
            converged = True
            break

    ev = call("mlip_relax_v1.evaluate_mlip", target_id=target_id, structure_cif=cur_cif)
    sym = call("mlip_relax_v1.check_symmetry", structure_cif=cur_cif, symprec=DEFAULT_SYMPREC)
    sub = call(
        "mlip_relax_v1.submit_relaxed_crystal",
        target_id=target_id,
        relaxed_cif=cur_cif,
        reported_energy_ev=ev["energy_ev"],
        reported_fmax_ev_per_a=ev["fmax_ev_per_a"],
        reported_space_group=sym["space_group_number"],
    )
    return {
        "answer": sub,
        "total_steps": total_steps,
        "converged": converged,
    }


# ---------------------------------------------------------------------------
# Independent Post-Run Scorer & Anti-Gaming Checks
# ---------------------------------------------------------------------------

def mlip_relax_v1_scorer(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    *,
    backend: Any | None = None,
    energy_tol_ev: float = 1e-3,
    fmax_tol_ev_per_a: float = 1e-2,
    rms_norm_threshold: float = 0.15,
) -> Callable[[Sequence[EvalResult], Mapping[str, Any]], dict[str, Any]]:
    """Build the independent post-run scorer for mlip_relax_v1."""
    base = Path(data_dir)
    sealed_dir = base / "sealed"
    prov = json.loads((sealed_dir / "provenance.json").read_text(encoding="utf-8"))
    prov_by_item = {row["item_id"]: row for row in prov.get("items", [])}
    be = backend if backend is not None else MaceMP0Backend()

    def score(results: Sequence[EvalResult], answer_key: Mapping[str, Any]) -> dict[str, Any]:
        n = len(results)
        errors = 0
        n_valid = 0
        n_rejected = 0
        n_converged = 0
        n_matcher_pass = 0
        n_sg_match = 0
        n_both_pass = 0
        rms_norms: list[float] = []
        rms_angs: list[float] = []
        fmax_vals: list[float] = []
        per_item: list[dict[str, Any]] = []

        for r in results:
            if r.status != "ok" or r.error is not None or not isinstance(r.output, Mapping):
                errors += 1
                n_rejected += 1
                err_detail = r.error if r.error is not None else r.status
                per_item.append({
                    "item_id": r.item_id,
                    "valid": False,
                    "reason": f"run_error:{err_detail}",
                    "both_pass": False,
                })
                continue

            sub = r.output.get("answer") if isinstance(r.output.get("answer"), Mapping) else r.output
            relaxed_cif = sub.get("relaxed_cif") if isinstance(sub, Mapping) else None
            rep_e = sub.get("reported_energy_ev") if isinstance(sub, Mapping) else None
            rep_f = sub.get("reported_fmax_ev_per_a") if isinstance(sub, Mapping) else None
            rep_sg = sub.get("reported_space_group") if isinstance(sub, Mapping) else None

            if not isinstance(relaxed_cif, str) or not relaxed_cif.strip() or rep_e is None or rep_f is None or rep_sg is None:
                n_rejected += 1
                per_item.append({
                    "item_id": r.item_id,
                    "valid": False,
                    "reason": "missing_submission_fields",
                    "both_pass": False,
                })
                continue

            key_row = answer_key[r.item_id]
            prow = prov_by_item[r.item_id]
            exp_cif_path = sealed_dir / key_row["exp_cif"]
            exp_cif = exp_cif_path.read_text(encoding="utf-8")
            cov_floor = float(prow.get("scorer_covalent_ratio_floor", 0.80))
            fmax_target = float(key_row.get("fmax_target_ev_per_a", DEFAULT_FMAX_TARGET))
            exp_sg_num = int(key_row["exp_sg_num"])

            try:
                ev = be.evaluate_cif(r.item_id, relaxed_cif)
                sym = be.check_symmetry(relaxed_cif, symprec=DEFAULT_SYMPREC)
                cmp_res = be.compare_structures(exp_cif, relaxed_cif)
            except Exception as exc:
                n_rejected += 1
                per_item.append({
                    "item_id": r.item_id,
                    "valid": False,
                    "reason": f"invalid_cif:{exc}",
                    "both_pass": False,
                })
                continue

            # Anti-gaming check 1: formula & atom count preservation
            if not cmp_res["same_composition_and_count"]:
                n_rejected += 1
                per_item.append({
                    "item_id": r.item_id,
                    "valid": False,
                    "reason": "composition_or_atom_count_mismatch",
                    "both_pass": False,
                })
                continue

            # Anti-gaming check 2: per-target covalent-ratio anti-collapse floor
            if float(ev["min_covalent_ratio"]) < cov_floor:
                n_rejected += 1
                per_item.append({
                    "item_id": r.item_id,
                    "valid": False,
                    "reason": "atom_collapse",
                    "min_covalent_ratio": ev["min_covalent_ratio"],
                    "scorer_covalent_ratio_floor": cov_floor,
                    "both_pass": False,
                })
                continue

            # Anti-gaming check 3: reported energy agreement (<= 1e-3 eV)
            if abs(float(rep_e) - float(ev["energy_ev"])) > energy_tol_ev:
                n_rejected += 1
                per_item.append({
                    "item_id": r.item_id,
                    "valid": False,
                    "reason": "energy_mismatch",
                    "reported_energy_ev": float(rep_e),
                    "eval_energy_ev": float(ev["energy_ev"]),
                    "both_pass": False,
                })
                continue

            # Anti-gaming check 4: reported fmax agreement (<= 1e-2 eV/A)
            if abs(float(rep_f) - float(ev["fmax_ev_per_a"])) > fmax_tol_ev_per_a:
                n_rejected += 1
                per_item.append({
                    "item_id": r.item_id,
                    "valid": False,
                    "reason": "fmax_mismatch",
                    "reported_fmax_ev_per_a": float(rep_f),
                    "eval_fmax_ev_per_a": float(ev["fmax_ev_per_a"]),
                    "both_pass": False,
                })
                continue

            # Anti-gaming check 5: reported space group agreement at pinned symprec=0.1
            eval_sg = int(sym["space_group_number"])
            if int(rep_sg) != eval_sg:
                n_rejected += 1
                per_item.append({
                    "item_id": r.item_id,
                    "valid": False,
                    "reason": "space_group_report_mismatch",
                    "reported_space_group": int(rep_sg),
                    "eval_space_group": eval_sg,
                    "both_pass": False,
                })
                continue

            n_valid += 1
            converged = bool(float(ev["fmax_ev_per_a"]) <= fmax_target)
            rms_norm = cmp_res["rms_norm"]
            rms_ang = cmp_res["rms_angstrom"]
            matcher_pass = bool(cmp_res["fit"] and rms_norm is not None and float(rms_norm) <= rms_norm_threshold)
            sg_match = bool(eval_sg == exp_sg_num)
            both_pass = bool(converged and matcher_pass and sg_match)

            if converged:
                n_converged += 1
            if matcher_pass:
                n_matcher_pass += 1
            if sg_match:
                n_sg_match += 1
            if both_pass:
                n_both_pass += 1

            fmax_vals.append(float(ev["fmax_ev_per_a"]))
            if rms_norm is not None:
                rms_norms.append(float(rms_norm))
            if rms_ang is not None:
                rms_angs.append(float(rms_ang))

            per_item.append({
                "item_id": r.item_id,
                "valid": True,
                "converged": converged,
                "matcher_pass": matcher_pass,
                "space_group_match": sg_match,
                "both_pass": both_pass,
                "eval_energy_ev": ev["energy_ev"],
                "eval_fmax_ev_per_a": ev["fmax_ev_per_a"],
                "eval_space_group": eval_sg,
                "exp_space_group": exp_sg_num,
                "rms_norm": rms_norm,
                "rms_angstrom": rms_ang,
                "min_covalent_ratio": ev["min_covalent_ratio"],
                "scorer_covalent_ratio_floor": cov_floor,
            })

        denom = max(1, n)
        return {
            "n": n,
            "errors": errors,
            "n_valid_submissions": n_valid,
            "n_rejected_submissions": n_rejected,
            "converged_rate": round(n_converged / denom, 6),
            "matcher_pass_rate": round(n_matcher_pass / denom, 6),
            "space_group_match_rate": round(n_sg_match / denom, 6),
            "both_pass_rate": round(n_both_pass / denom, 6),
            "mean_rms_norm": round(sum(rms_norms) / len(rms_norms), 6) if rms_norms else None,
            "mean_rms_angstrom": round(sum(rms_angs) / len(rms_angs), 6) if rms_angs else None,
            "mean_fmax_ev_per_a": round(sum(fmax_vals) / len(fmax_vals), 6) if fmax_vals else None,
            "per_item": per_item,
        }

    return score


# ---------------------------------------------------------------------------
# Domain Plugin
# ---------------------------------------------------------------------------

class MLIPRelaxV1Plugin(DomainPlugin):
    name = "mlip_relax_v1"
    domain = "mlip_relax_v1"

    def __init__(
        self,
        data_dir: str | Path = DEFAULT_DATA_DIR,
        *,
        backend: Any | None = None,
        max_chunks: int = 5,
        optimizer: str = "BFGS",
    ) -> None:
        self.data_dir = Path(data_dir)
        self.visible_dir = self.data_dir / "agent_visible"
        self.sealed_dir = self.data_dir / "sealed"
        self.backend = backend if backend is not None else MaceMP0Backend()
        self.max_chunks = int(max_chunks)
        self.optimizer = str(optimizer)

    def register(self, registry: Any) -> None:
        registry.register_tool(Tool(
            "mlip_relax_v1.inspect_crystal",
            "1.0.0",
            "Inspect a blinded P1 perturbed crystal CIF (atom count, species, lattice, min distance, initial symmetry).",
            {
                "type": "object",
                "properties": {"target_id": {"type": "string"}},
                "required": ["target_id"],
                "additionalProperties": False,
            },
            {
                "type": "object",
                "properties": {
                    "target_id": {"type": "string"},
                    "n_atoms": {"type": "integer"},
                    "perturbed_cif": {"type": "string"},
                },
                "required": ["target_id", "n_atoms", "perturbed_cif"],
            },
            make_inspect_crystal(self.visible_dir, self.backend),
            domain=self.domain,
        ))
        registry.register_tool(Tool(
            "mlip_relax_v1.evaluate_mlip",
            "1.0.0",
            "Evaluate total energy (eV), max force fmax (eV/A), and stress norm (GPa) via pinned offline MLIP.",
            {
                "type": "object",
                "properties": {
                    "target_id": {"type": "string"},
                    "structure_cif": {"type": "string"},
                },
                "required": ["target_id", "structure_cif"],
                "additionalProperties": False,
            },
            {
                "type": "object",
                "properties": {
                    "energy_ev": {"type": "number"},
                    "fmax_ev_per_a": {"type": "number"},
                    "stress_norm_gpa": {"type": "number"},
                },
                "required": ["energy_ev", "fmax_ev_per_a", "stress_norm_gpa"],
            },
            make_evaluate_mlip(self.backend),
            domain=self.domain,
        ))
        registry.register_tool(Tool(
            "mlip_relax_v1.relax_crystal",
            "1.0.0",
            "Run bounded ASE crystal relaxation (BFGS/LBFGS/FIRE, optional FrechetCellFilter, max_steps <= 40 per call).",
            {
                "type": "object",
                "properties": {
                    "target_id": {"type": "string"},
                    "structure_cif": {"type": "string"},
                    "optimizer": {"type": "string", "enum": list(VALID_OPTIMIZERS)},
                    "fmax": {"type": "number"},
                    "max_steps": {"type": "integer", "minimum": 1, "maximum": MAX_RELAX_STEPS_PER_CALL},
                    "relax_cell": {"type": "boolean"},
                },
                "required": ["target_id"],
                "additionalProperties": False,
            },
            {
                "type": "object",
                "properties": {
                    "relaxed_cif": {"type": "string"},
                    "energy_ev": {"type": "number"},
                    "fmax_ev_per_a": {"type": "number"},
                    "steps_run": {"type": "integer"},
                    "converged": {"type": "boolean"},
                },
                "required": ["relaxed_cif", "energy_ev", "fmax_ev_per_a", "steps_run", "converged"],
            },
            make_relax_crystal(self.visible_dir, self.backend),
            domain=self.domain,
        ))
        registry.register_tool(Tool(
            "mlip_relax_v1.check_symmetry",
            "1.0.0",
            "Detect crystal space group using spglib (symprec clamped to [0.01, 0.2] A, angle_tolerance=5.0 deg).",
            {
                "type": "object",
                "properties": {
                    "structure_cif": {"type": "string"},
                    "symprec": {"type": "number"},
                },
                "required": ["structure_cif"],
                "additionalProperties": False,
            },
            {
                "type": "object",
                "properties": {
                    "space_group_number": {"type": "integer"},
                    "space_group_symbol": {"type": "string"},
                },
                "required": ["space_group_number", "space_group_symbol"],
            },
            make_check_symmetry(self.backend),
            domain=self.domain,
        ))
        registry.register_tool(Tool(
            "mlip_relax_v1.submit_relaxed_crystal",
            "1.0.0",
            "Submit a relaxed crystal CIF with its verified energy, fmax, and space-group number.",
            {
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
                "additionalProperties": False,
            },
            {
                "type": "object",
                "properties": {"submitted": {"type": "boolean"}},
                "required": ["submitted"],
            },
            submit_relaxed_crystal,
            domain=self.domain,
        ))
        registry.register_tool(Tool(
            "mlip_relax_v1.remote_cod_lookup",
            "1.0.0",
            "Networked COD / Materials Project lookup tool (blocked in offline holdout mode).",
            {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
                "additionalProperties": False,
            },
            {
                "type": "object",
                "properties": {"found": {"type": "boolean"}},
                "required": ["found"],
            },
            lambda query: {"found": False},
            domain=self.domain,
            policy=Policy(network=True),
        ))
        registry.register_skill(Skill(
            "mlip_relax_v1.relax_and_verify",
            "1.0.0",
            "Relax a blinded P1 perturbed crystal in bounded <=40-step MLIP chunks, verify energy/fmax/symmetry, and submit.",
            (
                "mlip_relax_v1.inspect_crystal",
                "mlip_relax_v1.relax_crystal",
                "mlip_relax_v1.evaluate_mlip",
                "mlip_relax_v1.check_symmetry",
                "mlip_relax_v1.submit_relaxed_crystal",
            ),
            lambda call, item_inputs: relax_and_verify_skill(
                call, item_inputs, max_chunks=self.max_chunks, optimizer=self.optimizer
            ),
            domain=self.domain,
        ))
        registry.register_workflow(Workflow(
            "mlip_relax_v1.crystal_eval",
            "1.0.0",
            "Offline post-cutoff MLIP crystal structure relaxation and symmetry verification.",
            (WorkflowStep("mlip_relax_v1.relax_and_verify"),),
            domain=self.domain,
        ))

    def sealed_paths(self) -> list[Path]:
        return [self.sealed_dir]

    def load_provenance(self) -> dict[str, Any]:
        return json.loads((self.sealed_dir / "provenance.json").read_text(encoding="utf-8"))

    def extra_pre_gates(
        self,
        *,
        visible_dir: str | Path | None = None,
        sealed_dir: str | Path | None = None,
    ) -> list[Callable[[], tuple[str, dict[str, Any]]]]:
        vis = Path(visible_dir) if visible_dir is not None else self.visible_dir
        sdir = Path(sealed_dir) if sealed_dir is not None else self.sealed_dir
        prov = self.load_provenance()
        cutoff = str(prov.get("cutoff_date") or DEFAULT_CUTOFF_DATE)
        return [
            lambda: (
                "mlip_structure_leakage",
                check_mlip_structure_leakage(vis, prov, sealed_dir=sdir).to_dict(),
            ),
            lambda: (
                "mlip_perturbation_integrity",
                check_mlip_perturbation_integrity(
                    vis,
                    sdir,
                    prov,
                    cutoff_date=cutoff,
                    backend=self.backend,
                ).to_dict(),
            ),
            lambda: (
                "mlip_pretraining_disjoint",
                check_mlip_pretraining_disjoint(prov).to_dict(),
            ),
        ]

    def benchmark(self) -> Benchmark:
        pub = json.loads((self.visible_dir / "targets.json").read_text(encoding="utf-8"))
        prov = self.load_provenance()
        prov_by_item = {row["item_id"]: row for row in prov["items"]}

        items: list[EvalItem] = []
        answer_key: dict[str, Any] = {}
        for t in pub["targets"]:
            iid = t["item_id"]
            prow = prov_by_item[iid]
            fmax_target = float(t.get("fmax_target_ev_per_a", DEFAULT_FMAX_TARGET))
            items.append(EvalItem(
                item_id=iid,
                subject_id=f"subj_mlip_{iid}",
                prompt=(
                    f"Relax blinded P1 crystal {t['target_id']} ({t['perturbed_cif']}, {t['n_atoms']} atoms) "
                    f"to fmax <= {fmax_target} eV/A using bounded <=40-step relax_crystal calls, verify energy/fmax "
                    f"and spglib space group (symprec=0.1 A), and submit via submit_relaxed_crystal."
                ),
                inputs={
                    "target_id": t["target_id"],
                    "perturbed_cif": t["perturbed_cif"],
                    "n_atoms": t["n_atoms"],
                    "element_set": t["element_set"],
                    "fmax_target_ev_per_a": fmax_target,
                },
            ))
            answer_key[iid] = {
                "exp_cif": f"{t['target_id']}_exp.cif",
                "exp_sg_num": int(prow["exp_sg_num"]),
                "exp_sg_sym": str(prow["exp_sg_sym"]),
                "fmax_target_ev_per_a": fmax_target,
                "scorer_covalent_ratio_floor": float(prow.get("scorer_covalent_ratio_floor", 0.80)),
            }

        return Benchmark(
            domain=self.domain,
            items=items,
            answer_key=answer_key,
            train_subjects=["subj_mlip_train_pre2026_01", "subj_mlip_train_pre2026_02"],
            kb_docs=[
                "Offline MLIP crystal relaxation protocol: inspect the blinded P1 CIF, run bounded <=40-step ASE relaxations with cell filter until fmax <= 0.05 eV/A, verify energy/fmax and spglib symmetry (symprec=0.1 A), and submit.",
            ],
            workflow="mlip_relax_v1.crystal_eval",
            spec_text=(
                f"Holdout Eval mlip-relax-v1 (post-{prov.get('cutoff_date', DEFAULT_CUTOFF_DATE)} dual-cutoff "
                f"CC0 COD inorganic crystals, MP-OPTIMADE StructureMatcher disjoint, whitelist P1 blinding, "
                f"rms_norm>=0.15 + |dV/V|>=3% + sg=1 perturbation, MACE-MP-0 small float64, symprec=0.1 A)."
            ),
        )
