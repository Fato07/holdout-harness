"""Genomics reference plugin: synthetic toy sequences only."""

from __future__ import annotations

from ..contracts import Benchmark, DomainPlugin, EvalItem, Skill, Tool, Workflow, WorkflowStep
from ._common import skill_md

_COMPLEMENT = str.maketrans("ACGT", "TGCA")

# Toy reference table: synthetic sequence id -> toy annotation.
_TOY_ANNOTATIONS = {
    "TOYSEQ_A": "coding",
    "TOYSEQ_B": "noncoding",
    "TOYSEQ_C": "coding",
    "TOYSEQ_D": "noncoding",
}


def gc_content(sequence: str) -> dict:
    seq = sequence.upper()
    gc = sum(1 for c in seq if c in "GC")
    return {"gc": round(gc / len(seq), 4) if seq else 0.0, "length": len(seq)}


def reverse_complement(sequence: str) -> dict:
    return {"sequence": sequence.upper().translate(_COMPLEMENT)[::-1]}


def toy_annotation_lookup(sequence_id: str) -> dict:
    return {"annotation": _TOY_ANNOTATIONS.get(sequence_id, "unknown")}


def classify_by_gc(ctx, state):
    res = ctx.invoke("genomics.gc_content", {"sequence": state["sequence"]})
    return {"gc": res["gc"], "gc_class": "gc_rich" if res["gc"] >= 0.5 else "at_rich"}


def confirm_with_annotation(ctx, state):
    res = ctx.invoke("genomics.toy_annotation_lookup", {"sequence_id": state["sequence_id"]})
    return {"annotation": res["annotation"], "answer": f"{state['gc_class']}|{res['annotation']}"}


class GenomicsPlugin(DomainPlugin):
    name = "genomics_reference"
    version = "0.1.0"
    domain = "genomics"

    def register(self, registry) -> None:
        registry.register_tool(Tool(
            "genomics.gc_content", "0.1.0", "GC fraction and length of a DNA sequence.",
            {"type": "object", "properties": {"sequence": {"type": "string"}}, "required": ["sequence"], "additionalProperties": False},
            {"type": "object", "properties": {"gc": {"type": "number"}, "length": {"type": "integer"}}, "required": ["gc", "length"]},
            gc_content, domain=self.domain))
        registry.register_tool(Tool(
            "genomics.reverse_complement", "0.1.0", "Reverse complement of a DNA sequence.",
            {"type": "object", "properties": {"sequence": {"type": "string"}}, "required": ["sequence"], "additionalProperties": False},
            {"type": "object", "properties": {"sequence": {"type": "string"}}, "required": ["sequence"]},
            reverse_complement, domain=self.domain))
        registry.register_tool(Tool(
            "genomics.toy_annotation_lookup", "0.1.0", "Look up a synthetic toy annotation by sequence id.",
            {"type": "object", "properties": {"sequence_id": {"type": "string"}}, "required": ["sequence_id"], "additionalProperties": False},
            {"type": "object", "properties": {"annotation": {"type": "string"}}, "required": ["annotation"]},
            toy_annotation_lookup, domain=self.domain))
        registry.register_skill(Skill(
            "genomics.gc_classify", "0.1.0", "Classify a sequence as GC-rich or AT-rich.",
            ("genomics.gc_content",), classify_by_gc, domain=self.domain, skill_md=skill_md("genomics")))
        registry.register_skill(Skill(
            "genomics.annotate", "0.1.0", "Combine GC class with the toy annotation into the answer.",
            ("genomics.toy_annotation_lookup",), confirm_with_annotation, domain=self.domain,
            invariants=(lambda out: None if "|" in out.get("answer", "") else "answer must combine two fields",)))
        registry.register_workflow(Workflow(
            "genomics.toy_eval", "0.1.0", "Toy genomics holdout evaluation.",
            (WorkflowStep("genomics.gc_classify"), WorkflowStep("genomics.annotate")), domain=self.domain))

    def benchmark(self) -> Benchmark:
        rows = [
            ("g_item_1", "TOYSEQ_A", "GCGCGCAT"),
            ("g_item_2", "TOYSEQ_B", "ATATATGG"),
            ("g_item_3", "TOYSEQ_C", "GGCCGGAT"),
            ("g_item_4", "TOYSEQ_D", "AATTACGC"),
        ]
        items = [EvalItem(i, s, f"Classify toy sequence {s} by GC content and annotation.",
                          {"sequence": seq, "sequence_id": s}) for i, s, seq in rows]
        key = {}
        for i, s, seq in rows:
            gc = gc_content(seq)["gc"]
            key[i] = f"{'gc_rich' if gc >= 0.5 else 'at_rich'}|{_TOY_ANNOTATIONS[s]}"
        return Benchmark(self.domain, items, key, train_subjects=["TOYSEQ_TRAIN_1", "TOYSEQ_TRAIN_2"],
                         kb_docs=["Toy genomics notes: sequences are classified by GC fraction."],
                         workflow="genomics.toy_eval", spec_text="Toy genomics benchmark spec v0.1 (synthetic).")
