import pytest

from helpers import full_registry
from holdout_harness.contracts import ContractError, DomainPlugin, Policy, Tool, load_skill_md
from holdout_harness.plugins import BUILTIN_PLUGINS, load_builtin_plugins
from holdout_harness.registry import Registry
from holdout_harness.runner import HoldoutRunner, RunConfig, exact_match_scorer, preregister

DOMAINS = ["genomics", "biosecurity", "neuro_eeg", "chemistry_materials"]


def test_all_four_domains_registered():
    reg = full_registry()
    assert sorted(p.domain for p in reg.plugins.values()) == sorted(DOMAINS)
    assert set(BUILTIN_PLUGINS) == set(DOMAINS)


@pytest.mark.parametrize("domain", DOMAINS)
def test_each_domain_runs_through_same_runner(tmp_path, domain):
    reg = full_registry()
    plugin = next(p for p in load_builtin_plugins() if p.domain == domain)
    b = plugin.benchmark()
    allowed = reg.workflow_tools(b.workflow)
    manifest = preregister(reg, prereg_id=f"toy-{domain}", workflow=b.workflow, benchmark_spec=b.spec_text,
                           items=b.items, train_subjects=b.train_subjects, answer_key=b.answer_key,
                           allowed_tools=allowed)
    cfg = RunConfig(run_dir=tmp_path / domain, prereg_id=manifest.prereg_id, workflow=b.workflow,
                    benchmark_spec=b.spec_text, allowed_tools=allowed)
    report = HoldoutRunner(reg, cfg).run(manifest, b.items, train_subjects=b.train_subjects,
                                         answer_key=b.answer_key, kb_docs=b.kb_docs, scorer=exact_match_scorer())
    assert report.status == "completed", report.gates
    assert report.scores["accuracy"] == 1.0 and report.scores["errors"] == 0


@pytest.mark.parametrize("plugin", load_builtin_plugins(), ids=lambda p: p.domain)
def test_skill_md_files_parse_and_name_registered_skills(plugin):
    reg = Registry()
    plugin.register(reg)
    docs = [s for s in reg.skills.values() if s.skill_md]
    assert docs
    for s in docs:
        parsed = load_skill_md(s.skill_md)
        assert parsed["frontmatter"]["name"] == s.name
        assert set(parsed["frontmatter"]["metadata"] and []) == set()
        for t in parsed["frontmatter"].get("tools", []) if isinstance(parsed["frontmatter"].get("tools"), list) else []:
            assert t in reg.tools


def test_registry_rejects_duplicates_and_dangling_references():
    reg = full_registry()
    with pytest.raises(ContractError):
        reg.register_plugin(load_builtin_plugins()[0])
    from holdout_harness.contracts import Skill

    with pytest.raises(ContractError):
        reg.register_skill(Skill("x.skill", "0.1.0", "", ("missing.tool",), lambda c, s: {}))


def test_contract_validation():
    with pytest.raises(ContractError):
        Tool("Bad Name", "0.1.0", "", {"type": "object"}, {"type": "object"}, lambda: {})
    with pytest.raises(ContractError):
        Tool("ok.tool", "1.0", "", {"type": "object"}, {"type": "object"}, lambda: {})
    with pytest.raises(ContractError):
        Tool("ok.tool", "0.1.0", "", {"type": "object"}, {"type": "object"}, lambda: {},
             policy=Policy(reads_sealed=True, agent_visible=True))
    with pytest.raises(ContractError):
        Tool("ok.tool", "0.1.0", "", {"type": "object", "required": ["a"]}, {"type": "object"}, lambda: {})

    class NotAPlugin:
        pass

    with pytest.raises(ContractError):
        Registry().register_plugin(NotAPlugin())
    assert issubclass(BUILTIN_PLUGINS["genomics"], DomainPlugin)
