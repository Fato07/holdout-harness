"""Registry for Tools, Skills, Workflows and domain plugins, with policy metadata."""

from __future__ import annotations

import hashlib
import inspect
from pathlib import Path
from typing import Any, Iterator

from .contracts import ContractError, DomainPlugin, Skill, Tool, Workflow, check_name, check_version


def _source_sha256(obj: Any) -> str:
    """Hash the source of a callable, falling back to its qualified name."""
    try:
        src = inspect.getsource(obj)
    except (OSError, TypeError):
        src = f"{getattr(obj, '__module__', '?')}.{getattr(obj, '__qualname__', repr(obj))}"
    return hashlib.sha256(src.encode("utf-8")).hexdigest()


class Registry:
    """In-memory registry. Names are unique within each kind."""

    def __init__(self) -> None:
        self.tools: dict[str, Tool] = {}
        self.skills: dict[str, Skill] = {}
        self.workflows: dict[str, Workflow] = {}
        self.plugins: dict[str, DomainPlugin] = {}

    # -- registration -----------------------------------------------------
    def register_tool(self, tool: Tool) -> Tool:
        if tool.name in self.tools:
            raise ContractError(f"tool {tool.name!r} already registered")
        self.tools[tool.name] = tool
        return tool

    def register_skill(self, skill: Skill) -> Skill:
        if skill.name in self.skills:
            raise ContractError(f"skill {skill.name!r} already registered")
        missing = [t for t in skill.tools if t not in self.tools]
        if missing:
            raise ContractError(f"skill {skill.name!r} references unregistered tools {missing}")
        if skill.skill_md is not None and not Path(skill.skill_md).is_file():
            raise ContractError(f"skill {skill.name!r}: SKILL.md not found at {skill.skill_md}")
        self.skills[skill.name] = skill
        return skill

    def register_workflow(self, workflow: Workflow) -> Workflow:
        if workflow.name in self.workflows:
            raise ContractError(f"workflow {workflow.name!r} already registered")
        missing = [s.skill for s in workflow.steps if s.skill not in self.skills]
        if missing:
            raise ContractError(f"workflow {workflow.name!r} references unregistered skills {missing}")
        self.workflows[workflow.name] = workflow
        return workflow

    def register_plugin(self, plugin: DomainPlugin) -> DomainPlugin:
        if not isinstance(plugin, DomainPlugin):
            raise ContractError("plugin must subclass DomainPlugin")
        check_name(plugin.name, "plugin")
        check_version(plugin.version, f"plugin {plugin.name}")
        if not plugin.domain:
            raise ContractError(f"plugin {plugin.name!r}: domain must be set")
        if plugin.name in self.plugins:
            raise ContractError(f"plugin {plugin.name!r} already registered")
        plugin.register(self)
        self.plugins[plugin.name] = plugin
        return plugin

    # -- lookup -----------------------------------------------------------
    def tool(self, name: str) -> Tool:
        try:
            return self.tools[name]
        except KeyError:
            raise ContractError(f"unknown tool {name!r}") from None

    def skill(self, name: str) -> Skill:
        try:
            return self.skills[name]
        except KeyError:
            raise ContractError(f"unknown skill {name!r}") from None

    def workflow(self, name: str) -> Workflow:
        try:
            return self.workflows[name]
        except KeyError:
            raise ContractError(f"unknown workflow {name!r}") from None

    def workflow_tools(self, workflow_name: str) -> list[str]:
        """All tool names reachable from a workflow through its skills."""
        names: list[str] = []
        for step in self.workflow(workflow_name).steps:
            for t in self.skill(step.skill).tools:
                if t not in names:
                    names.append(t)
        return names

    # -- version and policy metadata (for the pre-registration manifest) ---
    def component_records(self, workflow_name: str | None = None) -> list[dict[str, Any]]:
        """Version + source-hash records for components, sorted for hashing.

        If workflow_name is given, only that workflow, its skills and the tools
        those skills declare are included.
        """
        if workflow_name is None:
            wf_names = sorted(self.workflows)
            skill_names = sorted(self.skills)
            tool_names = sorted(self.tools)
        else:
            wf_names = [workflow_name]
            skill_names = sorted({s.skill for s in self.workflow(workflow_name).steps})
            tool_names = sorted(self.workflow_tools(workflow_name))
        records: list[dict[str, Any]] = []
        for n in tool_names:
            t = self.tools[n]
            records.append({
                "kind": "tool", "name": n, "version": t.version, "domain": t.domain,
                "sha256": _source_sha256(t.fn), "policy": t.policy.to_dict(),
            })
        for n in skill_names:
            s = self.skills[n]
            rec: dict[str, Any] = {
                "kind": "skill", "name": n, "version": s.version, "domain": s.domain,
                "sha256": _source_sha256(s.run), "tools": list(s.tools),
            }
            if s.skill_md is not None:
                rec["skill_md_sha256"] = hashlib.sha256(Path(s.skill_md).read_bytes()).hexdigest()
            records.append(rec)
        for n in wf_names:
            w = self.workflows[n]
            records.append({
                "kind": "workflow", "name": n, "version": w.version, "domain": w.domain,
                "sha256": hashlib.sha256(repr(w.to_config()).encode("utf-8")).hexdigest(),
            })
        for n in sorted(self.plugins):
            p = self.plugins[n]
            records.append({"kind": "plugin", "name": n, "version": p.version, "domain": p.domain})
        return records

    def __iter__(self) -> Iterator[str]:
        return iter(sorted(self.tools))
