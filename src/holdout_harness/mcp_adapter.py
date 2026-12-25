"""Zero-dependency MCP-compatible adapter.

Exports registered Tools (and optionally Skills) as MCP tool descriptors
('tools/list' shape: name, description, inputSchema) and dispatches
'tools/call' requests while enforcing:

  * an allowlist of tool names fixed by the pre-registration manifest,
  * agent_visible and reads_sealed policy flags,
  * offline mode (network tools blocked unless explicitly allowed),
  * read-only mode (file-writing tools blocked),
  * sealed-path boundaries (any argument resolving into sealed material),
  * input and output schema validation,

and logs every call, allowed or blocked, to the tamper-evident audit trace.
No MCP SDK is required; a real MCP server can wrap this dispatcher later.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping

from .contracts import SchemaError, iter_strings
from .integrity import AuditTrace, path_touches_sealed
from .registry import Registry


class ToolBlocked(PermissionError):
    """Raised internally when policy blocks a call."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class MCPAdapter:
    def __init__(
        self,
        registry: Registry,
        *,
        allowed_tools: Iterable[str],
        trace: AuditTrace,
        sealed_paths: Iterable[str | Path] = (),
        offline: bool = True,
        read_only: bool = True,
        expose_skills: bool = False,
        base_dir: str | Path | None = None,
    ) -> None:
        self.registry = registry
        self.allowed = set(allowed_tools)
        self.trace = trace
        self.sealed_paths = [Path(p) for p in sealed_paths]
        self.offline = offline
        self.read_only = read_only
        self.expose_skills = expose_skills
        self.base_dir = base_dir
        self.calls = 0
        self.blocked = 0

    # -- descriptors ------------------------------------------------------
    def list_tools(self) -> dict[str, Any]:
        """MCP 'tools/list' result for the tools the agent may see."""
        tools = []
        for name in sorted(self.allowed):
            t = self.registry.tools.get(name)
            if t is None or not t.policy.agent_visible or t.policy.reads_sealed:
                continue
            if self.offline and t.policy.network:
                continue
            tools.append({
                "name": t.name,
                "description": t.description,
                "inputSchema": dict(t.input_schema),
                "annotations": {"readOnlyHint": not t.policy.writes_files, "openWorldHint": t.policy.network},
            })
        if self.expose_skills:
            for s in sorted(self.registry.skills.values(), key=lambda s: s.name):
                tools.append({
                    "name": f"skill.{s.name}",
                    "description": s.description,
                    "inputSchema": {"type": "object"},
                })
        return {"tools": tools}

    # -- policy -----------------------------------------------------------
    def _check_policy(self, name: str, args: Mapping[str, Any], caller: str = "agent") -> None:
        if name not in self.allowed:
            raise ToolBlocked("not_allowlisted")
        t = self.registry.tools.get(name)
        if t is None:
            raise ToolBlocked("unknown_tool")
        if t.policy.reads_sealed:
            raise ToolBlocked("sealed_reading_tool")
        if not t.policy.agent_visible and caller != "skill":
            raise ToolBlocked("not_agent_visible")
        if self.offline and t.policy.network:
            raise ToolBlocked("network_blocked_offline")
        if self.read_only and t.policy.writes_files:
            raise ToolBlocked("writes_blocked_read_only")
        for s in iter_strings(args):
            if self.sealed_paths and path_touches_sealed(s, self.sealed_paths, self.base_dir):
                raise ToolBlocked("sealed_path_access")
            for sp in self.sealed_paths:
                sp_str = str(sp)
                if sp_str and (sp_str in s or sp.name and sp.name in s and "sealed" in sp.name):
                    raise ToolBlocked("sealed_path_reference")

    def _error(self, message: str) -> dict[str, Any]:
        return {"content": [{"type": "text", "text": message}], "isError": True}

    # -- dispatch ---------------------------------------------------------
    def call_tool(self, name: str, args: Mapping[str, Any] | None = None, *, caller: str = "agent") -> dict[str, Any]:
        """MCP 'tools/call'. Always returns an MCP-shaped result; never raises
        policy or schema errors to the caller."""
        args = dict(args or {})
        self.calls += 1
        try:
            self._check_policy(name, args, caller)
            out = self.registry.tool(name).call(args)
        except ToolBlocked as e:
            self.blocked += 1
            self.trace.append("tool_call", tool=name, caller=caller, status="blocked", reason=e.reason, args=_safe(args))
            return self._error(f"blocked: {e.reason}")
        except SchemaError as e:
            self.blocked += 1
            self.trace.append("tool_call", tool=name, caller=caller, status="rejected", reason="schema", detail=str(e), args=_safe(args))
            return self._error(f"invalid arguments or output: {e}")
        except Exception as e:  # tool crashed; log type only
            self.trace.append("tool_call", tool=name, caller=caller, status="error", reason=type(e).__name__, args=_safe(args))
            return self._error(f"tool error: {type(e).__name__}")
        self.trace.append("tool_call", tool=name, caller=caller, status="ok", args=_safe(args), output_sha256=_hash(out))
        return {"content": [{"type": "json", "json": out}], "isError": False, "structuredContent": out}

    def invoke_for_skill(self, name: str, args: Mapping[str, Any]) -> Any:
        """Invoker handed to Skills. Same policy as agent calls, tagged caller=skill.

        Allowlisted tools marked not agent-visible may be used by runner-side
        skills (they are never listed to the agent); sealed-reading tools
        remain blocked for every caller.
        """
        res = self.call_tool(name, args, caller="skill")
        if res["isError"]:
            raise RuntimeError(res["content"][0]["text"])
        return res["structuredContent"]


def _hash(obj: Any) -> str:
    from .integrity import sha256_json

    return sha256_json(obj)


def _safe(args: Mapping[str, Any]) -> dict[str, Any]:
    """Arguments are logged as-is; callers must not pass secrets as arguments."""
    return dict(args)
