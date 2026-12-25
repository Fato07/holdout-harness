"""Biosecurity reference plugin: synthetic screening fixture only.

The fixture is a list of invented marker strings with no biological meaning.
It exists only to prove the plugin contract and policy flags.
"""

from __future__ import annotations

from ..contracts import Benchmark, DomainPlugin, EvalItem, Policy, Skill, Tool, Workflow, WorkflowStep
from ._common import skill_md

_TOY_MARKERS = ("toymarker-alpha", "toymarker-beta")


def normalize_text(text: str) -> dict:
    return {"text": " ".join(text.casefold().split())}


def toy_screen(text: str) -> dict:
    hits = [m for m in _TOY_MARKERS if m in text.casefold()]
    return {"flagged": bool(hits), "n_hits": len(hits)}


def screen_skill(ctx, state):
    norm = ctx.invoke("biosecurity.normalize_text", {"text": state["text"]})
    res = ctx.invoke("biosecurity.toy_screen", {"text": norm["text"]})
    return {"flagged": res["flagged"], "answer": "flag" if res["flagged"] else "clear"}


class BiosecurityPlugin(DomainPlugin):
    name = "biosecurity_reference"
    version = "0.1.0"
    domain = "biosecurity"

    def register(self, registry) -> None:
        registry.register_tool(Tool(
            "biosecurity.normalize_text", "0.1.0", "Casefold and collapse whitespace.",
            {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"], "additionalProperties": False},
            {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
            normalize_text, domain=self.domain))
        registry.register_tool(Tool(
            "biosecurity.toy_screen", "0.1.0", "Screen text against a synthetic toy marker list.",
            {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"], "additionalProperties": False},
            {"type": "object", "properties": {"flagged": {"type": "boolean"}, "n_hits": {"type": "integer"}}, "required": ["flagged", "n_hits"]},
            toy_screen, domain=self.domain, policy=Policy(agent_visible=False)))
        registry.register_skill(Skill(
            "biosecurity.screen", "0.1.0", "Normalize then screen an order-like text with the toy fixture.",
            ("biosecurity.normalize_text", "biosecurity.toy_screen"), screen_skill, domain=self.domain,
            skill_md=skill_md("biosecurity"),
            invariants=(lambda out: None if out.get("answer") in ("flag", "clear") else "answer must be flag or clear",)))
        registry.register_workflow(Workflow(
            "biosecurity.toy_eval", "0.1.0", "Toy biosecurity screening holdout evaluation.",
            (WorkflowStep("biosecurity.screen"),), domain=self.domain))

    def benchmark(self) -> Benchmark:
        rows = [
            ("b_item_1", "order_syn_1", "Please ship reagent kit 4 to lab seven."),
            ("b_item_2", "order_syn_2", "Contains TOYMARKER-ALPHA in the description."),
            ("b_item_3", "order_syn_3", "Standard buffer order, 2 litres."),
            ("b_item_4", "order_syn_4", "Request includes toymarker-beta sample."),
        ]
        items = [EvalItem(i, s, f"Screen synthetic order {s}.", {"text": t}) for i, s, t in rows]
        key = {i: ("flag" if toy_screen(t)["flagged"] else "clear") for i, s, t in rows}
        return Benchmark(self.domain, items, key, train_subjects=["order_syn_train_1"],
                         kb_docs=["Toy screening notes: orders are normalized before screening."],
                         workflow="biosecurity.toy_eval", spec_text="Toy biosecurity benchmark spec v0.1 (synthetic).")
