"""Chemistry/materials reference plugin: synthetic toy molecules only."""

from __future__ import annotations

from ..contracts import Benchmark, DomainPlugin, EvalItem, Policy, Skill, Tool, Workflow, WorkflowStep
from ._common import skill_md

_ATOMIC_MASS = {"H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999, "S": 32.06}


def parse_formula(formula: str) -> dict:
    counts: dict[str, int] = {}
    i = 0
    while i < len(formula):
        if not formula[i].isupper():
            raise ValueError(f"bad formula at position {i}")
        el = formula[i]
        i += 1
        if i < len(formula) and formula[i].islower():
            el += formula[i]
            i += 1
        j = i
        while j < len(formula) and formula[j].isdigit():
            j += 1
        counts[el] = counts.get(el, 0) + (int(formula[i:j]) if j > i else 1)
        i = j
    return {"counts": counts}


def molar_mass(counts: dict) -> dict:
    unknown = sorted(e for e in counts if e not in _ATOMIC_MASS)
    if unknown:
        raise ValueError(f"unknown elements {unknown}")
    return {"mass": round(sum(_ATOMIC_MASS[e] * n for e, n in counts.items()), 3)}


def mass_skill(ctx, state):
    counts = ctx.invoke("chem.parse_formula", {"formula": state["formula"]})["counts"]
    return {"counts": counts, "mass": ctx.invoke("chem.molar_mass", {"counts": counts})["mass"]}


def class_skill(ctx, state):
    return {"answer": "heavy" if state["mass"] >= 30.0 else "light"}


class ChemistryMaterialsPlugin(DomainPlugin):
    name = "chemistry_materials_reference"
    version = "0.1.0"
    domain = "chemistry_materials"

    def register(self, registry) -> None:
        registry.register_tool(Tool(
            "chem.parse_formula", "0.1.0", "Parse a simple molecular formula into element counts.",
            {"type": "object", "properties": {"formula": {"type": "string"}}, "required": ["formula"], "additionalProperties": False},
            {"type": "object", "properties": {"counts": {"type": "object"}}, "required": ["counts"]},
            parse_formula, domain=self.domain))
        registry.register_tool(Tool(
            "chem.molar_mass", "0.1.0", "Molar mass from element counts (toy element table).",
            {"type": "object", "properties": {"counts": {"type": "object"}}, "required": ["counts"], "additionalProperties": False},
            {"type": "object", "properties": {"mass": {"type": "number"}}, "required": ["mass"]},
            molar_mass, domain=self.domain))
        registry.register_tool(Tool(
            "chem.remote_property_lookup", "0.1.0", "Placeholder for a networked property database lookup.",
            {"type": "object", "properties": {"formula": {"type": "string"}}, "required": ["formula"], "additionalProperties": False},
            {"type": "object", "properties": {"found": {"type": "boolean"}}, "required": ["found"]},
            lambda formula: {"found": False}, domain=self.domain, policy=Policy(network=True)))
        registry.register_tool(Tool(
            "chem.write_report", "0.1.0", "Placeholder for a file-writing report tool.",
            {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"], "additionalProperties": False},
            {"type": "object", "properties": {"written": {"type": "boolean"}}, "required": ["written"]},
            lambda path: {"written": False}, domain=self.domain, policy=Policy(writes_files=True)))
        registry.register_skill(Skill(
            "chem.compute_mass", "0.1.0", "Parse a formula and compute its molar mass.",
            ("chem.parse_formula", "chem.molar_mass"), mass_skill, domain=self.domain,
            skill_md=skill_md("chemistry_materials")))
        registry.register_skill(Skill(
            "chem.classify_mass", "0.1.0", "Classify a molecule as heavy or light by molar mass.",
            ("chem.molar_mass",), class_skill, domain=self.domain))
        registry.register_workflow(Workflow(
            "chem.toy_eval", "0.1.0", "Toy chemistry holdout evaluation.",
            (WorkflowStep("chem.compute_mass"), WorkflowStep("chem.classify_mass")), domain=self.domain))

    def benchmark(self) -> Benchmark:
        rows = [("c_item_1", "mol_syn_1", "H2O"), ("c_item_2", "mol_syn_2", "C6H12O6"),
                ("c_item_3", "mol_syn_3", "CH4"), ("c_item_4", "mol_syn_4", "H2SO4")]
        items, key = [], {}
        for i, s, f in rows:
            items.append(EvalItem(i, s, f"Classify synthetic molecule {s} by molar mass.", {"formula": f}))
            key[i] = "heavy" if molar_mass(parse_formula(f)["counts"])["mass"] >= 30.0 else "light"
        return Benchmark(self.domain, items, key, train_subjects=["mol_syn_train_1"],
                         kb_docs=["Toy chemistry notes: molar masses use a small element table."],
                         workflow="chem.toy_eval", spec_text="Toy chemistry benchmark spec v0.1 (synthetic).")
