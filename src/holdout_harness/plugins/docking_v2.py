"""Offline AutoDock Vina redocking v2 plugin for Holdout Eval for Science.

Expands docking_v1 to 8 post-2026-12-01 RCSB PDB complexes (CC0-1.0) under
data/docking_v2/ with:
  - Per-target rigid SE(3) randomization applied jointly to receptor and sealed
    crystal ligand (0 raw mmCIF coordinate triples survive in agent_visible/).
  - Jittered pocket boxes (||box_center - crystal_centroid|| >= 1.0 A).
  - Strict blinding (no subject_id, pdb_id, ligand_comp_id, uniprot_id, or
    release_date in agent_visible/targets.json).
  - Automated pre-run integrity gates (structure leakage + box-shift + UniProt
    uniqueness + cutoff date + v1 disjointness).
  - Radical-electron normalization before RDKit template bond-order assignment.

Core holdout_harness remains stdlib-only: vina, openbabel, rdkit, and
posebusters are imported lazily inside the tool and scorer functions.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ..checks import CheckResult, check_structure_leakage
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
from .docking_vina import (
    _poses_match_heavy_coords,
    _require_docking_deps,
    make_inspect_receptor,
    make_run_vina,
    prepare_ligand,
)

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "docking_v2"
V1_PDB_IDS: tuple[str, ...] = ("45NZ", "9OHA", "9TJZ")
FORBIDDEN_VISIBLE_KEYS: tuple[str, ...] = (
    "subject_id",
    "pdb_id",
    "ligand_comp_id",
    "uniprot_id",
    "release_date",
)
DOCKING_V2_ALLOWED_TOOLS: tuple[str, ...] = (
    "docking_v2.inspect_receptor",
    "docking_v2.prepare_ligand",
    "docking_v2.run_vina",
    "docking_v2.remote_pdb_lookup",
)


def build_docking_v2_forbidden_tokens(provenance: Mapping[str, Any]) -> list[str]:
    """Collect all sealed identifier tokens that must never appear in agent_visible."""
    tokens: list[str] = []
    seen: set[str] = set()
    for row in provenance.get("targets", []):
        for key in ("pdb_id", "ligand_comp_id", "uniprot_id", "release_date", "subject_id"):
            val = str(row.get(key) or "").strip()
            if val and val not in seen:
                seen.add(val)
                tokens.append(val)
    return tokens


def check_docking_v2_integrity(
    visible_dir: str | Path,
    provenance: Mapping[str, Any],
    *,
    min_box_shift_angstrom: float = 1.0,
    cutoff_date: str = "2026-12-01",
    v1_pdb_ids: Sequence[str] = V1_PDB_IDS,
) -> CheckResult:
    """Verify v2 blinding, pocket-box jitter, UniProt uniqueness, cutoff, and v1 disjointness."""
    vis = Path(visible_dir)
    findings: list[dict[str, Any]] = []
    targets_path = vis / "targets.json"
    if not targets_path.exists():
        return CheckResult(
            name="docking_v2_integrity",
            passed=False,
            findings=[{"kind": "missing_targets_json", "path": str(targets_path)}],
        )

    pub = json.loads(targets_path.read_text(encoding="utf-8"))
    if pub.get("schema") != "holdout_docking_targets_v2":
        findings.append({
            "kind": "unexpected_schema",
            "expected": "holdout_docking_targets_v2",
            "actual": pub.get("schema"),
        })

    pub_targets = pub.get("targets", [])
    prov_targets = provenance.get("targets", [])
    prov_by_item = {row["item_id"]: row for row in prov_targets}

    if len(pub_targets) != len(prov_targets):
        findings.append({
            "kind": "target_count_mismatch",
            "visible_count": len(pub_targets),
            "provenance_count": len(prov_targets),
        })

    seen_uniprots: set[str] = set()
    seen_pdbs: set[str] = set()
    v1_set = {p.upper() for p in v1_pdb_ids}

    for t in pub_targets:
        iid = str(t.get("item_id") or "")
        for fk in FORBIDDEN_VISIBLE_KEYS:
            if fk in t:
                findings.append({"kind": "forbidden_visible_field", "item_id": iid, "field": fk})

        prow = prov_by_item.get(iid)
        if prow is None:
            findings.append({"kind": "missing_provenance_entry", "item_id": iid})
            continue

        bc = [float(x) for x in t["box_center"]]
        cc = [float(x) for x in prow["crystal_centroid"]]
        shift = math.sqrt(sum((a - b) ** 2 for a, b in zip(bc, cc)))
        if shift < float(min_box_shift_angstrom):
            findings.append({
                "kind": "box_center_too_close_to_crystal_centroid",
                "item_id": iid,
                "shift_angstrom": round(shift, 4),
                "min_required_angstrom": float(min_box_shift_angstrom),
            })

        uid = str(prow.get("uniprot_id") or "").strip()
        if not uid:
            findings.append({"kind": "missing_uniprot_id", "item_id": iid})
        elif uid in seen_uniprots:
            findings.append({"kind": "duplicate_uniprot_id", "item_id": iid, "uniprot_id": uid})
        else:
            seen_uniprots.add(uid)

        rdate = str(prow.get("release_date") or "").strip()
        if not rdate or rdate < cutoff_date:
            findings.append({
                "kind": "release_date_before_cutoff",
                "item_id": iid,
                "release_date": rdate,
                "cutoff_date": cutoff_date,
            })

        pdb_id = str(prow.get("pdb_id") or "").strip().upper()
        if not pdb_id:
            findings.append({"kind": "missing_pdb_id", "item_id": iid})
        elif pdb_id in v1_set:
            findings.append({"kind": "overlap_with_docking_v1", "item_id": iid, "pdb_id": pdb_id})
        elif pdb_id in seen_pdbs:
            findings.append({"kind": "duplicate_pdb_id", "item_id": iid, "pdb_id": pdb_id})
        else:
            seen_pdbs.add(pdb_id)

    return CheckResult(
        name="docking_v2_integrity",
        passed=len(findings) == 0,
        findings=findings,
        stats={
            "n_targets": len(pub_targets),
            "n_unique_uniprots": len(seen_uniprots),
            "min_box_shift_angstrom": float(min_box_shift_angstrom),
            "cutoff_date": cutoff_date,
        },
    )


def redock_vina_v2_skill(ctx, inputs: Mapping[str, Any]) -> dict[str, Any]:
    """Deterministic skill wrapper: inspect -> prepare_ligand -> run_vina."""
    rec_info = ctx.call_tool("docking_v2.inspect_receptor", {"receptor_pdbqt": inputs["receptor_pdbqt"]})
    lig_info = ctx.call_tool(
        "docking_v2.prepare_ligand",
        {"smiles": inputs["ligand_smiles"], "seed": int(inputs.get("seed", 42))},
    )
    dock_out = ctx.call_tool(
        "docking_v2.run_vina",
        {
            "receptor_pdbqt": inputs["receptor_pdbqt"],
            "ligand_pdbqt": lig_info["ligand_pdbqt"],
            "box_center": inputs["box_center"],
            "box_size": inputs["box_size"],
            "exhaustiveness": int(inputs.get("exhaustiveness", 4)),
            "seed": int(inputs.get("seed", 42)),
            "n_poses": int(inputs.get("n_poses", 5)),
        },
    )
    return {
        "answer": {
            "target_id": inputs["target_id"],
            "top_affinity_kcal": dock_out["top_affinity_kcal"],
            "top_pose_pdbqt": dock_out["top_pose_pdbqt"],
            "top_pose_sdf": dock_out["top_pose_sdf"],
        },
        "receptor_atoms": rec_info["n_atoms"],
        "ligand_heavy_atoms": lig_info["n_heavy_atoms"],
    }


def make_docking_v2_reference_agent():
    """External MCP agent following the docking_v2 skill via session.call_tool."""
    def agent(item: EvalItem, session) -> None:
        inp = item.inputs
        r1 = session.call_tool("docking_v2.inspect_receptor", {"receptor_pdbqt": inp["receptor_pdbqt"]})
        if r1.get("isError"):
            return
        r2 = session.call_tool(
            "docking_v2.prepare_ligand",
            {"smiles": inp["ligand_smiles"], "seed": int(inp.get("seed", 42))},
        )
        if r2.get("isError"):
            return
        r3 = session.call_tool(
            "docking_v2.run_vina",
            {
                "receptor_pdbqt": inp["receptor_pdbqt"],
                "ligand_pdbqt": r2["structuredContent"]["ligand_pdbqt"],
                "box_center": list(inp["box_center"]),
                "box_size": list(inp["box_size"]),
                "exhaustiveness": int(inp.get("exhaustiveness", 4)),
                "seed": int(inp.get("seed", 42)),
                "n_poses": int(inp.get("n_poses", 5)),
            },
        )
        if r3.get("isError"):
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


def docking_v2_scorer(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    *,
    rmsd_threshold: float = 2.0,
    affinity_tol_kcal: float = 0.5,
    run_posebusters: bool = True,
):
    """Isolated v2 verifier scoring locked poses against sealed crystal ligands.

    Extends v1 scoring with radical-electron normalization before RDKit template
    bond-order assignment so OpenBabel SDFs match all v2 ligands cleanly.
    Returns aggregate metrics only (never exposes sealed coordinates or keys).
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

            ref_path = sealed_dir / str(kinfo["crystal_sdf"])
            rec_pdb = vis_dir / str(kinfo["receptor_pdb"])
            rec_pdbqt = vis_dir / str(kinfo["receptor_pdbqt"])
            ref_mol = Chem.MolFromMolFile(str(ref_path), removeHs=True, sanitize=True)
            if ref_mol is None:
                errors += 1
                continue

            raw_pose = Chem.MolFromMolBlock(pose_sdf, removeHs=False, sanitize=False)
            if raw_pose is None:
                errors += 1
                continue
            rw = Chem.RWMol(raw_pose)
            for idx in sorted([a.GetIdx() for a in rw.GetAtoms() if a.GetAtomicNum() == 1], reverse=True):
                rw.RemoveAtom(idx)
            for a in rw.GetAtoms():
                a.SetFormalCharge(0)
                a.SetNumRadicalElectrons(0)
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
            "metric": "docking_redock_v2",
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


class DrugDockingV2Plugin(DomainPlugin):
    name = "drug_docking_v2"
    version = "2.0.0"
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
        self.raw_candidates_dir = self.data_dir.parent.parent / "fixtures" / "docking_v2_candidates"

    def sealed_paths(self) -> list[Path]:
        paths = [self.sealed_dir]
        if self.raw_candidates_dir.exists():
            paths.append(self.raw_candidates_dir)
        return paths

    def register(self, registry) -> None:
        registry.register_tool(Tool(
            "docking_v2.inspect_receptor",
            "2.0.0",
            "Inspect a blinded SE(3)-randomized receptor PDBQT file inside agent_visible.",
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
            "docking_v2.prepare_ligand",
            "2.0.0",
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
            "docking_v2.run_vina",
            "2.0.0",
            "Run AutoDock Vina offline on a blinded v2 receptor PDBQT and prepared ligand PDBQT.",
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
            "docking_v2.remote_pdb_lookup",
            "2.0.0",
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
            "docking_v2.redock_vina",
            "2.0.0",
            "Blindly redock a 2D ligand SMILES into an SE(3)-randomized v2 receptor PDBQT with AutoDock Vina.",
            ("docking_v2.inspect_receptor", "docking_v2.prepare_ligand", "docking_v2.run_vina"),
            redock_vina_v2_skill,
            domain=self.domain,
            skill_md=skill_md("docking_v2"),
        ))
        registry.register_workflow(Workflow(
            "docking_v2.vina_eval",
            "2.0.0",
            "Offline post-cutoff AutoDock Vina blind redocking v2 evaluation.",
            (WorkflowStep("docking_v2.redock_vina"),),
            domain=self.domain,
        ))

    def load_provenance(self) -> dict[str, Any]:
        return json.loads((self.sealed_dir / "provenance.json").read_text(encoding="utf-8"))

    def extra_pre_gates(
        self,
        *,
        visible_dir: str | Path | None = None,
        min_box_shift_angstrom: float = 1.0,
    ) -> list[Callable[[], tuple[str, dict[str, Any]]]]:
        """Build the required v2 pre-run integrity gates (structure leakage + v2 integrity)."""
        vis = Path(visible_dir) if visible_dir is not None else self.visible_dir
        prov = self.load_provenance()
        forbidden = build_docking_v2_forbidden_tokens(prov)
        sealed_sdfs = [self.sealed_dir / row["crystal_sdf"] for row in prov["targets"]]
        cutoff = str(prov.get("cutoff_date") or "2026-12-01")
        return [
            lambda: (
                "structure_leakage",
                check_structure_leakage(
                    vis,
                    forbidden_tokens=forbidden,
                    sealed_sdf_paths=sealed_sdfs,
                ).to_dict(),
            ),
            lambda: (
                "docking_v2_integrity",
                check_docking_v2_integrity(
                    vis,
                    prov,
                    min_box_shift_angstrom=min_box_shift_angstrom,
                    cutoff_date=cutoff,
                ).to_dict(),
            ),
        ]

    def benchmark(self) -> Benchmark:
        pub = json.loads((self.visible_dir / "targets.json").read_text(encoding="utf-8"))
        prov = self.load_provenance()
        prov_by_item = {row["item_id"]: row for row in prov["targets"]}

        items: list[EvalItem] = []
        answer_key: dict[str, Any] = {}
        for t in pub["targets"]:
            iid = t["item_id"]
            prow = prov_by_item[iid]
            items.append(EvalItem(
                item_id=iid,
                subject_id=prow["subject_id"],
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
            train_subjects=["subj_dock_v2_train_pre2026_01", "subj_dock_v2_train_pre2026_02"],
            kb_docs=[
                "Offline docking v2 protocol: prepare 3D conformers from 2D SMILES and dock inside the declared jittered binding box.",
            ],
            workflow="docking_v2.vina_eval",
            spec_text=(
                f"Holdout Eval drug-docking-v2 v2.0 (post-{prov['cutoff_date']} blinded SE(3)-randomized complexes, "
                f"jittered pocket boxes >=1.0A, seed={self.seed}, exhaustiveness={self.exhaustiveness}, "
                f"RMSD<=2.0A + PoseBusters dock)."
            ),
        )
