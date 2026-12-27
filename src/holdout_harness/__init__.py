"""Holdout Eval for Science: domain-agnostic scientific agent evaluation harness with SHA-256 pre-registration, sealed answer keys, offline MCP isolation, and leakage/split gates."""

from .agent_runner import AgentBudget, AgentSession, SUBMIT_TOOL_NAME, run_agent_eval
from .contracts import Benchmark, DomainPlugin, EvalItem, EvalResult, Policy, Skill, SkillContext, Tool, Workflow, WorkflowStep
from .integrity import AuditTrace, IntegrityError, PreRegistrationManifest, build_manifest, verify_manifest, verify_trace
from .mcp_adapter import MCPAdapter, ToolBlocked
from .registry import Registry
from .runner import HoldoutRunner, RunConfig, RunReport, exact_match_scorer, preregister

__all__ = [
    "AgentBudget",
    "AgentSession",
    "AuditTrace",
    "Benchmark",
    "DomainPlugin",
    "EvalItem",
    "EvalResult",
    "HoldoutRunner",
    "IntegrityError",
    "MCPAdapter",
    "Policy",
    "PreRegistrationManifest",
    "Registry",
    "RunConfig",
    "RunReport",
    "SUBMIT_TOOL_NAME",
    "Skill",
    "SkillContext",
    "Tool",
    "ToolBlocked",
    "Workflow",
    "WorkflowStep",
    "build_manifest",
    "exact_match_scorer",
    "preregister",
    "run_agent_eval",
    "verify_manifest",
    "verify_trace",
]
