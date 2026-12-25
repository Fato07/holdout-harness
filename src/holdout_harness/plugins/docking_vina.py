"""Offline AutoDock Vina redocking plugin for Holdout Eval for Science.

Uses blinded post-cutoff public PDB complexes stored under data/docking_v1/
(agent_visible/ for receptors and SMILES; sealed/ for hidden crystal ligands).
Core holdout_harness remains stdlib-only: vina, openbabel, rdkit, and
posebusters are imported lazily inside the tool and scorer functions.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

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
from ._common import skill_md

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "docking_v1"


def _require_docking_deps():
    try:
        from openbabel import pybel  # type: ignore
        from rdkit import Chem  # type: ignore
        from rdkit.Chem import AllChem, rdMolAlign  # type: ignore
        from vina import Vina  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Docking dependencies missing; run inside /workspace/holdout_harness/.venv-docking"
        ) from exc
    return pybel, Chem, AllChem, rdMolAlign, Vina


def _resolve_visible_file(visible_dir: Path, filename: str) -> Path:
    if "/" in filename or "\\" in filename or ".." in filename:
        raise ValueError("receptor filename must be a plain basename inside agent_visible")
    path = (visible_dir / filename).resolve()
    root = visible_dir.resolve()
    if root not in path.parents:
        raise PermissionError("path escapes agent_visible directory")
    if not path.exists():
        raise FileNotFoundError(f"missing receptor file: {filename}")
    return path


def make_inspect_receptor(visible_dir: Path):
    def inspect_receptor(receptor_pdbqt: str) -> dict[str, Any]:
        path = _resolve_visible_file(visible_dir, receptor_pdbqt)
        atom_lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.startswith("ATOM")]
        return {"receptor_pdbqt": receptor_pdbqt, "n_atoms": len(atom_lines)}
    return inspect_receptor


def prepare_ligand(smiles: str, seed: int = 42) -> dict[str, Any]:
    """Generate a deterministic 3D conformer from 2D SMILES and convert to PDBQT."""
    pybel, Chem, AllChem, _, _ = _require_docking_deps()
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("invalid SMILES string")
    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    status = AllChem.EmbedMolecule(mol_h, params)
    if status != 0:
        raise RuntimeError("RDKit 3D conformer embedding failed")
    AllChem.MMFFOptimizeMolecule(mol_h, maxIters=200)
    sdf_block = Chem.MolToMolBlock(mol_h)
    ob_mol = pybel.readstring("sdf", sdf_block)
    pdbqt_str = ob_mol.write("pdbqt")
    # Strip any OpenBabel REMARK/TITLE lines that might vary across platforms
    clean_lines = [
        ln for ln in pdbqt_str.splitlines()
        if ln.startswith(("ROOT", "ENDROOT", "BRANCH", "ENDBRANCH", "ATOM", "HETATM", "TORSDOF"))
    ]
    return {
        "ligand_pdbqt": "\n".join(clean_lines) + "\n",
        "n_heavy_atoms": int(mol.GetNumHeavyAtoms()),
    }


def make_run_vina(visible_dir: Path, *, default_cpu: int = 4):
    def run_vina(
        receptor_pdbqt: str,
        ligand_pdbqt: str,
        box_center: list[float],
        box_size: list[float],
        exhaustiveness: int = 4,
        seed: int = 42,
        n_poses: int = 3,
    ) -> dict[str, Any]:
        pybel, _, _, _, Vina = _require_docking_deps()
        rec_path = _resolve_visible_file(visible_dir, receptor_pdbqt)
        if len(box_center) != 3 or len(box_size) != 3:
            raise ValueError("box_center and box_size must have length 3")
        v = Vina(sf_name="vina", cpu=int(default_cpu), seed=int(seed), verbosity=0)
        v.set_receptor(str(rec_path))
        v.set_ligand_from_string(ligand_pdbqt)
        v.compute_vina_maps(center=[float(x) for x in box_center], box_size=[float(x) for x in box_size])
        v.dock(exhaustiveness=int(exhaustiveness), n_poses=int(n_poses))
        energies = v.energies(n_poses=int(n_poses))
        affinities = [round(float(row[0]), 3) for row in energies]
        top_pose_pdbqt = v.poses(n_poses=1)
        ob_pose = pybel.readstring("pdbqt", top_pose_pdbqt)
        ob_pose.removeh()
        sdf_lines = ob_pose.write("sdf").splitlines()
        if len(sdf_lines) > 1:
            sdf_lines[1] = "  HoldoutHarness3D"
        top_pose_sdf = "\n".join(sdf_lines) + "\n"
        return {
            "top_affinity_kcal": affinities[0],
            "affinities_kcal": affinities,
            "top_pose_pdbqt": top_pose_pdbqt,
            "top_pose_sdf": top_pose_sdf,
            "seed": int(seed),
            "exhaustiveness": int(exhaustiveness),
        }
    return run_vina


def redock_vina_skill(ctx, state: Mapping[str, Any]) -> dict[str, Any]:
    """Deterministic reference docking skill over MCP."""
    rec_info = ctx.invoke("docking.inspect_receptor", {"receptor_pdbqt": state["receptor_pdbqt"]})
    if rec_info["n_atoms"] <= 0:
        raise ValueError("receptor has no atoms")
    lig = ctx.invoke("docking.prepare_ligand", {"smiles": state["ligand_smiles"], "seed": int(state["seed"])})
    docked = ctx.invoke(
        "docking.run_vina",
        {
            "receptor_pdbqt": state["receptor_pdbqt"],
            "ligand_pdbqt": lig["ligand_pdbqt"],
            "box_center": list(state["box_center"]),
            "box_size": list(state["box_size"]),
            "exhaustiveness": int(state["exhaustiveness"]),
            "seed": int(state["seed"]),
            "n_poses": 3,
        },
    )
    return {
        "answer": {
            "target_id": state["target_id"],
            "top_affinity_kcal": docked["top_affinity_kcal"],
            "top_pose_pdbqt": docked["top_pose_pdbqt"],
            "top_pose_sdf": docked["top_pose_sdf"],
            "seed": docked["seed"],
            "exhaustiveness": docked["exhaustiveness"],
        }
    }


def make_docking_reference_agent():
    """Reference external agent that drives the MCP session directly."""
    def agent(item: EvalItem, session) -> None:
        inp = item.inputs
        r1 = session.call_tool("docking.inspect_receptor", {"receptor_pdbqt": inp["receptor_pdbqt"]})
        if r1["isError"]:
            return
        r2 = session.call_tool("docking.prepare_ligand", {"smiles": inp["ligand_smiles"], "seed": int(inp["seed"])})
        if r2["isError"]:
            return
        r3 = session.call_tool(
            "docking.run_vina",
            {
                "receptor_pdbqt": inp["receptor_pdbqt"],
                "ligand_pdbqt": r2["structuredContent"]["ligand_pdbqt"],
                "box_center": list(inp["box_center"]),
                "box_size": list(inp["box_size"]),
                "exhaustiveness": int(inp["exhaustiveness"]),
                "seed": int(inp["seed"]),
                "n_poses": 3,
            },
        )
        if r3["isError"]:
            return
        d = r3["structuredContent"]
        session.call_tool(
            "harness.submit_answer",
            {
                "answer": {
                    "target_id": inp["target_id"],
                    "top_affinity_kcal": d["top_affinity_kcal"],
                    "top_pose_pdbqt": d["top_pose_pdbqt"],
                    "top_pose_sdf": d["top_pose_sdf"],
                    "seed": d["seed"],
                    "exhaustiveness": d["exhaustiveness"],
                }
            },
        )
    return agent



def _pdbqt_heavy_atoms(clean_pdbqt: str) -> list[tuple[str, float, float, float]]:
    """Extract (element, x, y, z) for non-hydrogen ATOM/HETATM lines in a single-pose PDBQT."""
    atoms: list[tuple[str, float, float, float]] = []
    for line in clean_pdbqt.splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        if len(line) < 54:
            continue
        ad_type = line[77:79].strip().upper() if len(line) >= 78 else ""
        atom_name = line[12:16].strip().upper()
        if ad_type in ("H", "HD", "HS") or (not ad_type and atom_name.startswith("H")):
            continue
        if ad_type == "A":
            elem = "C"
        elif ad_type in ("CL", "BR", "SI", "MG", "ZN", "FE", "MN", "CA", "CU"):
            elem = ad_type
        elif ad_type:
            elem = ad_type[0]
        else:
            elem = "".join(ch for ch in atom_name if ch.isalpha())[:2] or "C"
        try:
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            continue
        atoms.append((elem, x, y, z))
    return atoms


def _poses_match_heavy_coords(pose_mol, clean_pdbqt: str, tol_angstrom: float = 0.05) -> bool:
    """Verify 1-to-1 heavy-atom coordinate agreement between top_pose_sdf and top_pose_pdbqt."""
    pdbqt_atoms = _pdbqt_heavy_atoms(clean_pdbqt)
    n_heavy = pose_mol.GetNumAtoms()
    if len(pdbqt_atoms) != n_heavy or n_heavy == 0:
        return False
    conf = pose_mol.GetConformer()
    used: set[int] = set()
    tol_sq = tol_angstrom * tol_angstrom
    for i in range(n_heavy):
        elem = pose_mol.GetAtomWithIdx(i).GetSymbol().upper()
        pos = conf.GetAtomPosition(i)
        best_j = -1
        best_d2 = tol_sq + 1.0
        for j, (pe, px, py, pz) in enumerate(pdbqt_atoms):
            if j in used or pe != elem:
                continue
            d2 = (pos.x - px) ** 2 + (pos.y - py) ** 2 + (pos.z - pz) ** 2
            if d2 <= tol_sq and d2 < best_d2:
                best_d2 = d2
                best_j = j
        if best_j < 0:
            return False
        used.add(best_j)
    return len(used) == n_heavy


def docking_scorer(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    *,
    rmsd_threshold: float = 2.0,
    affinity_tol_kcal: float = 0.5,
    run_posebusters: bool = True,
):
    """Isolated verifier scoring locked poses against sealed crystal ligands.

    Returns aggregate metrics only (never exposes sealed coordinates or keys).
    Checks:
      1. Pose parseability, atom-count match, and in-box centroid.
      2. Symmetry-corrected in-place heavy-atom RMSD (<= rmsd_threshold).
      3. PoseBusters 'dock' mode physical/chemical validity.
      4. Pose-to-affinity consistency via Vina single-point rescoring.
    """
    base = Path(data_dir)
    vis_dir = base / "agent_visible"
    sealed_dir = base / "sealed"

    def score(results: Sequence[EvalResult], key: Mapping[str, Any]) -> Mapping[str, Any]:
        _, Chem, AllChem, rdMolAlign, Vina = _require_docking_deps()
        buster = None
        if run_posebusters:
            from posebusters import PoseBusters  # type: ignore
            buster = PoseBusters(config="dock")

        n = len(results)
        n_rmsd_pass = 0
        n_pb_pass = 0
        n_both_pass = 0
        n_aff_ok = 0
        rmsds: list[float] = []
        errors = 0

        for r in results:
            if r.status != "ok":
                errors += 1
                continue
            ans = r.output.get("answer")
            kinfo = key.get(r.item_id)
            if not isinstance(ans, Mapping) or not isinstance(kinfo, Mapping):
                errors += 1
                continue

            pose_sdf = str(ans.get("top_pose_sdf") or "")
            pose_pdbqt = str(ans.get("top_pose_pdbqt") or "")
            reported_aff = ans.get("top_affinity_kcal")
            if not pose_sdf.strip() or not pose_pdbqt.strip() or not isinstance(reported_aff, (int, float)):
                errors += 1
                continue

            # Load sealed crystal ligand & receptor
            ref_path = sealed_dir / str(kinfo["crystal_sdf"])
            rec_pdb = vis_dir / str(kinfo["receptor_pdb"])
            rec_pdbqt = vis_dir / str(kinfo["receptor_pdbqt"])
            ref_mol = Chem.MolFromMolFile(str(ref_path), removeHs=True, sanitize=True)
            if ref_mol is None:
                errors += 1
                continue

            # Parse submitted pose and assign bond orders from reference template
            raw_pose = Chem.MolFromMolBlock(pose_sdf, removeHs=False, sanitize=False)
            if raw_pose is None:
                errors += 1
                continue
            rw = Chem.RWMol(raw_pose)
            for idx in sorted([a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 1], reverse=True):
                rw.RemoveAtom(idx)
            for a in rw.GetAtoms():
                a.SetFormalCharge(0)
                a.SetNumExplicitHs(0)
                a.SetNoImplicit(False)
            for b in rw.GetBonds():
                b.SetBondType(Chem.BondType.SINGLE)
                b.SetIsAromatic(False)
            raw_pose = rw.GetMol()
            if raw_pose.GetNumAtoms() != ref_mol.GetNumHeavyAtoms():
                errors += 1
                continue
            try:
                pose_mol = AllChem.AssignBondOrdersFromTemplate(ref_mol, raw_pose)
                Chem.SanitizeMol(pose_mol)
            except Exception:
                errors += 1
                continue

            # Check pose centroid is inside the declared binding box
            box_center = [float(x) for x in kinfo["box_center"]]
            box_size = [float(x) for x in kinfo["box_size"]]
            conf = pose_mol.GetConformer()
            pts = [conf.GetAtomPosition(i) for i in range(pose_mol.GetNumAtoms())]
            cx = sum(p.x for p in pts) / len(pts)
            cy = sum(p.y for p in pts) / len(pts)
            cz = sum(p.z for p in pts) / len(pts)
            in_box = all(
                abs(c - bc) <= (bs / 2.0) + 1.0
                for c, bc, bs in zip((cx, cy, cz), box_center, box_size)
            )
            if not in_box:
                errors += 1
                continue

            # 1. In-place symmetry-corrected heavy-atom RMSD (NO alignment)
            try:
                rmsd = float(rdMolAlign.CalcRMS(pose_mol, ref_mol))
            except Exception:
                errors += 1
                continue
            if not math.isfinite(rmsd):
                errors += 1
                continue
            rmsds.append(rmsd)
            rmsd_ok = rmsd <= rmsd_threshold

            # 2. Pose-to-affinity consistency via Vina single-point rescoring
            # First require exact 1-to-1 heavy-atom coordinate agreement (<= 0.05 A)
            # between top_pose_sdf and top_pose_pdbqt so they cannot be decoupled.
            aff_ok = False
            clean_pdbqt = "\n".join(l for l in pose_pdbqt.splitlines() if not l.startswith(("MODEL", "ENDMDL"))) + "\n"
            if _poses_match_heavy_coords(pose_mol, clean_pdbqt, tol_angstrom=0.05):
                try:
                    v = Vina(sf_name="vina", cpu=1, seed=int(kinfo.get("seed", 42)), verbosity=0)
                    v.set_receptor(str(rec_pdbqt))
                    v.set_ligand_from_string(clean_pdbqt)
                    v.compute_vina_maps(center=box_center, box_size=box_size)
                    recomputed = float(v.score()[0])
                    aff_ok = abs(recomputed - float(reported_aff)) <= affinity_tol_kcal
                except Exception:
                    aff_ok = False

            # 3. PoseBusters physical/chemical validity
            pb_ok = True
            if buster is not None:
                try:
                    df = buster.bust([pose_mol], None, str(rec_pdb))
                    bool_cols = [c for c in df.columns if df[c].dtype == bool]
                    pb_ok = bool(df[bool_cols].iloc[0].all()) if bool_cols else False
                except Exception:
                    pb_ok = False

            if aff_ok:
                n_aff_ok += 1
            if rmsd_ok and aff_ok:
                n_rmsd_pass += 1
            if pb_ok and aff_ok:
                n_pb_pass += 1
            if rmsd_ok and pb_ok and aff_ok:
                n_both_pass += 1

        return {
            "metric": "docking_redock_v1",
            "n": n,
            "n_rmsd_pass": n_rmsd_pass,
            "rmsd_pass_rate": round(n_rmsd_pass / n, 4) if n else 0.0,
            "n_pb_pass": n_pb_pass,
            "pb_pass_rate": round(n_pb_pass / n, 4) if n else 0.0,
            "n_both_pass": n_both_pass,
            "both_pass_rate": round(n_both_pass / n, 4) if n else 0.0,
            "n_affinity_consistent": n_aff_ok,
            "mean_rmsd_angstrom": round(sum(rmsds) / len(rmsds), 4) if rmsds else None,
            "rmsd_threshold_angstrom": rmsd_threshold,
            "errors": errors,
        }

    return score


class DrugDockingVinaPlugin(DomainPlugin):
    name = "drug_docking_vina"
    version = "1.0.0"
    domain = "chemistry_materials"

    def __init__(
        self,
        data_dir: str | Path = DEFAULT_DATA_DIR,
        *,
        seed: int = 42,
        exhaustiveness: int = 4,
        cpu: int = 4,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.visible_dir = self.data_dir / "agent_visible"
        self.sealed_dir = self.data_dir / "sealed"
        self.seed = int(seed)
        self.exhaustiveness = int(exhaustiveness)
        self.cpu = int(cpu)
        self.raw_candidates_dir = self.data_dir.parent.parent / "fixtures" / "docking_candidates"

    def sealed_paths(self) -> list[Path]:
        paths = [self.sealed_dir]
        if self.raw_candidates_dir.exists():
            paths.append(self.raw_candidates_dir)
        return paths

    def register(self, registry) -> None:
        registry.register_tool(Tool(
            "docking.inspect_receptor",
            "1.0.0",
            "Inspect a blinded receptor PDBQT file inside the agent-visible workspace.",
            {
                "type": "object",
                "properties": {"receptor_pdbqt": {"type": "string"}},
                "required": ["receptor_pdbqt"],
                "additionalProperties": False,
            },
            {
                "type": "object",
                "properties": {"receptor_pdbqt": {"type": "string"}, "n_atoms": {"type": "integer"}},
                "required": ["receptor_pdbqt", "n_atoms"],
            },
            make_inspect_receptor(self.visible_dir),
            domain=self.domain,
        ))
        registry.register_tool(Tool(
            "docking.prepare_ligand",
            "1.0.0",
            "Generate a deterministic 3D ligand conformer and PDBQT from a 2D SMILES string.",
            {
                "type": "object",
                "properties": {"smiles": {"type": "string"}, "seed": {"type": "integer"}},
                "required": ["smiles"],
                "additionalProperties": False,
            },
            {
                "type": "object",
                "properties": {"ligand_pdbqt": {"type": "string"}, "n_heavy_atoms": {"type": "integer"}},
                "required": ["ligand_pdbqt", "n_heavy_atoms"],
            },
            prepare_ligand,
            domain=self.domain,
        ))
        registry.register_tool(Tool(
            "docking.run_vina",
            "1.0.0",
            "Run AutoDock Vina offline on a blinded receptor PDBQT and prepared ligand PDBQT.",
            {
                "type": "object",
                "properties": {
                    "receptor_pdbqt": {"type": "string"},
                    "ligand_pdbqt": {"type": "string"},
                    "box_center": {"type": "array"},
                    "box_size": {"type": "array"},
                    "exhaustiveness": {"type": "integer"},
                    "seed": {"type": "integer"},
                    "n_poses": {"type": "integer"},
                },
                "required": ["receptor_pdbqt", "ligand_pdbqt", "box_center", "box_size"],
                "additionalProperties": False,
            },
            {
                "type": "object",
                "properties": {
                    "top_affinity_kcal": {"type": "number"},
                    "affinities_kcal": {"type": "array"},
                    "top_pose_pdbqt": {"type": "string"},
                    "top_pose_sdf": {"type": "string"},
                    "seed": {"type": "integer"},
                    "exhaustiveness": {"type": "integer"},
                },
                "required": ["top_affinity_kcal", "top_pose_pdbqt", "top_pose_sdf"],
            },
            make_run_vina(self.visible_dir, default_cpu=self.cpu),
            domain=self.domain,
        ))
        registry.register_tool(Tool(
            "docking.remote_pdb_lookup",
            "1.0.0",
            "Networked RCSB PDB lookup tool (blocked in offline holdout mode).",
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
            "docking.redock_vina",
            "1.0.0",
            "Blindly redock a 2D ligand SMILES into a blinded receptor PDBQT with AutoDock Vina.",
            ("docking.inspect_receptor", "docking.prepare_ligand", "docking.run_vina"),
            redock_vina_skill,
            domain=self.domain,
            skill_md=skill_md("docking_vina"),
        ))
        registry.register_workflow(Workflow(
            "docking.vina_eval",
            "1.0.0",
            "Offline post-cutoff AutoDock Vina blind redocking evaluation.",
            (WorkflowStep("docking.redock_vina"),),
            domain=self.domain,
        ))

    def load_provenance(self) -> dict[str, Any]:
        return json.loads((self.sealed_dir / "provenance.json").read_text(encoding="utf-8"))

    def benchmark(self) -> Benchmark:
        pub = json.loads((self.visible_dir / "targets.json").read_text(encoding="utf-8"))
        prov = self.load_provenance()
        prov_by_item = {row["item_id"]: row for row in prov["targets"]}

        items: list[EvalItem] = []
        answer_key: dict[str, Any] = {}
        for t in pub["targets"]:
            iid = t["item_id"]
            items.append(EvalItem(
                item_id=iid,
                subject_id=t["subject_id"],
                prompt=(
                    f"Redock blinded ligand for {t['target_id']} into receptor {t['receptor_pdbqt']} "
                    f"using AutoDock Vina with seed={self.seed} and exhaustiveness={self.exhaustiveness}."
                ),
                inputs={
                    "target_id": t["target_id"],
                    "receptor_pdbqt": t["receptor_pdbqt"],
                    "ligand_smiles": t["ligand_smiles"],
                    "box_center": t["box_center"],
                    "box_size": t["box_size"],
                    "seed": self.seed,
                    "exhaustiveness": self.exhaustiveness,
                },
            ))
            prow = prov_by_item[iid]
            answer_key[iid] = {
                "crystal_sdf": prow["crystal_sdf"],
                "receptor_pdb": t["receptor_pdb"],
                "receptor_pdbqt": t["receptor_pdbqt"],
                "box_center": t["box_center"],
                "box_size": t["box_size"],
                "seed": self.seed,
            }

        return Benchmark(
            domain=self.domain,
            items=items,
            answer_key=answer_key,
            train_subjects=["subj_dock_train_pre2025_01", "subj_dock_train_pre2025_02"],
            kb_docs=[
                "Offline docking protocol: prepare 3D conformers from 2D SMILES and dock inside the declared binding box.",
            ],
            workflow="docking.vina_eval",
            spec_text=(
                f"Holdout Eval drug-docking-vina v1.0 (post-{prov['cutoff_date']} blinded complexes, "
                f"seed={self.seed}, exhaustiveness={self.exhaustiveness}, RMSD<=2.0A + PoseBusters dock)."
            ),
        )
