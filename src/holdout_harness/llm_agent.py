"""Stdlib-only Gemini MCP agent adapter for Holdout Eval for Science.

Drives any domain plugin through `run_agent_eval` and `AgentSession` using
Gemini's native function-calling REST API, preserving Gemini 3.x
`thoughtSignature` and `id` fields on tool calls and recording exact token
usage and tool-call statistics.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from .agent_runner import SUBMIT_TOOL_NAME, AgentCallable, AgentSession
from .contracts import EvalItem

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

TransportCallable = Callable[[str, Mapping[str, Any]], Mapping[str, Any]]
ToolFormatterCallable = Callable[[str, Mapping[str, Any]], Any]

_TYPE_MAP = {
    "object": "OBJECT",
    "array": "ARRAY",
    "string": "STRING",
    "number": "NUMBER",
    "integer": "INTEGER",
    "boolean": "BOOLEAN",
}


@dataclass(frozen=True)
class GeminiConfig:
    model: str = "gemini-3.5-flash-lite"
    api_key_env: str = "GEMINI_API_KEY"
    temperature: float = 0.0
    max_output_tokens: int = 1024
    max_turns: int = 10
    timeout_sec: float = 45.0
    max_retries: int = 5
    base_retry_delay_sec: float = 2.0
    min_request_interval_sec: float = 0.0


@dataclass
class LLMRunStats:
    model_requested: str
    model_versions_seen: list[str] = field(default_factory=list)
    api_calls: int = 0
    retries: int = 0
    tool_calls_total: int = 0
    tool_calls_by_name: dict[str, int] = field(default_factory=dict)
    prompt_tokens: int = 0
    candidate_tokens: int = 0
    total_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_requested": self.model_requested,
            "model_versions_seen": list(self.model_versions_seen),
            "api_calls": self.api_calls,
            "retries": self.retries,
            "tool_calls_total": self.tool_calls_total,
            "tool_calls_by_name": dict(sorted(self.tool_calls_by_name.items())),
            "prompt_tokens": self.prompt_tokens,
            "candidate_tokens": self.candidate_tokens,
            "total_tokens": self.total_tokens,
        }


def sanitize_schema_for_gemini(schema: Mapping[str, Any] | None) -> dict[str, Any]:
    """Convert a JSON Schema dict into a Gemini-compatible OpenAPI schema."""
    if not schema or not isinstance(schema, Mapping):
        return {"type": "OBJECT"}

    raw_type = schema.get("type")
    if isinstance(raw_type, list):
        raw_type = next((t for t in raw_type if t != "null"), "string")
    g_type = _TYPE_MAP.get(str(raw_type).lower(), "OBJECT") if raw_type else "OBJECT"

    out: dict[str, Any] = {"type": g_type}
    if "description" in schema and isinstance(schema["description"], str):
        out["description"] = schema["description"]
    if "enum" in schema and isinstance(schema["enum"], list):
        out["enum"] = list(schema["enum"])

    if g_type == "OBJECT":
        props = schema.get("properties")
        if isinstance(props, Mapping) and props:
            out["properties"] = {
                str(k): sanitize_schema_for_gemini(v if isinstance(v, Mapping) else {})
                for k, v in props.items()
            }
        req = schema.get("required")
        if isinstance(req, list) and req:
            out["required"] = [str(x) for x in req]
    elif g_type == "ARRAY":
        items = schema.get("items")
        out["items"] = sanitize_schema_for_gemini(items if isinstance(items, Mapping) else {"type": "string"})

    return out


def _to_gemini_tool_name(mcp_name: str) -> str:
    return mcp_name.replace(".", "__")


def _extract_mcp_payload(mcp_resp: Mapping[str, Any]) -> Any:
    if mcp_resp.get("isError"):
        content = mcp_resp.get("content", [])
        msg = content[0].get("text", "tool error") if content else "tool error"
        return {"error": msg}
    if "structuredContent" in mcp_resp and mcp_resp["structuredContent"] is not None:
        return mcp_resp["structuredContent"]
    content = mcp_resp.get("content", [])
    if not content:
        return {"ok": True}
    first = content[0]
    if "json" in first:
        return first["json"]
    text = first.get("text", "")
    try:
        return json.loads(text)
    except Exception:
        return {"text": text}


def _default_gemini_transport(config: GeminiConfig, stats: LLMRunStats) -> TransportCallable:
    api_key = os.environ.get(config.api_key_env, "")
    if not api_key:
        raise RuntimeError(f"Environment variable {config.api_key_env} is not set.")

    last_call_ts = [0.0]

    def _call(model: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        url = f"{GEMINI_API_BASE}/{model}:generateContent"
        body = json.dumps(payload).encode("utf-8")

        for attempt in range(config.max_retries + 1):
            if config.min_request_interval_sec > 0:
                elapsed = time.monotonic() - last_call_ts[0]
                if elapsed < config.min_request_interval_sec:
                    time.sleep(config.min_request_interval_sec - elapsed)

            req = urllib.request.Request(
                url,
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": api_key,
                },
                method="POST",
            )
            last_call_ts[0] = time.monotonic()
            try:
                with urllib.request.urlopen(req, timeout=config.timeout_sec) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")[:400]
                if exc.code in (429, 500, 502, 503, 504) and attempt < config.max_retries:
                    stats.retries += 1
                    delay = config.base_retry_delay_sec * (2 ** attempt)
                    time.sleep(delay)
                    continue
                raise RuntimeError(f"Gemini HTTP {exc.code}: {err_body}") from exc
            except urllib.error.URLError as exc:
                if attempt < config.max_retries:
                    stats.retries += 1
                    delay = config.base_retry_delay_sec * (2 ** attempt)
                    time.sleep(delay)
                    continue
                raise RuntimeError(f"Gemini network error: {exc}") from exc

        raise RuntimeError("Gemini request exhausted retries")

    return _call


def make_gemini_mcp_agent(
    *,
    config: GeminiConfig | None = None,
    system_prompt: str,
    submit_answer_schema: Mapping[str, Any] | None = None,
    tool_response_formatter: ToolFormatterCallable | None = None,
    transport: TransportCallable | None = None,
) -> tuple[AgentCallable, LLMRunStats]:
    """Build an AgentCallable that drives an MCP AgentSession with Gemini."""
    cfg = config or GeminiConfig()
    stats = LLMRunStats(model_requested=cfg.model)
    call_api = transport or _default_gemini_transport(cfg, stats)

    def _agent(item: EvalItem, session: AgentSession) -> None:
        listing = session.list_tools()["tools"]
        name_map: dict[str, str] = {}
        declarations: list[dict[str, Any]] = []

        for tool in listing:
            mcp_name = str(tool["name"])
            g_name = _to_gemini_tool_name(mcp_name)
            name_map[g_name] = mcp_name
            schema = tool.get("inputSchema") or {"type": "object"}
            if mcp_name == SUBMIT_TOOL_NAME and submit_answer_schema is not None:
                schema = {
                    "type": "object",
                    "properties": {"answer": dict(submit_answer_schema)},
                    "required": ["answer"],
                }
            declarations.append({
                "name": g_name,
                "description": str(tool.get("description", "")),
                "parameters": sanitize_schema_for_gemini(schema),
            })

        user_msg = (
            f"Holdout item_id: {item.item_id}\n"
            f"Inputs: {json.dumps(dict(item.inputs), sort_keys=True)}\n"
            f"Task: {item.prompt}\n"
            f"Use the available offline tools and submit your final answer with "
            f"{_to_gemini_tool_name(SUBMIT_TOOL_NAME)}."
        )
        contents: list[dict[str, Any]] = [
            {"role": "user", "parts": [{"text": user_msg}]}
        ]

        for _ in range(cfg.max_turns):
            if session.submitted or session.budget_exceeded is not None:
                break

            payload: dict[str, Any] = {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": contents,
                "tools": [{"functionDeclarations": declarations}],
                "toolConfig": {"functionCallingConfig": {"mode": "AUTO"}},
                "generationConfig": {
                    "temperature": cfg.temperature,
                    "maxOutputTokens": cfg.max_output_tokens,
                },
            }

            resp = call_api(cfg.model, payload)
            stats.api_calls += 1

            mv = resp.get("modelVersion")
            if isinstance(mv, str) and mv and mv not in stats.model_versions_seen:
                stats.model_versions_seen.append(mv)

            usage = resp.get("usageMetadata") or {}
            pt = int(usage.get("promptTokenCount", 0) or 0)
            ct = int(usage.get("candidatesTokenCount", 0) or 0)
            tt = int(usage.get("totalTokenCount", pt + ct) or 0)
            stats.prompt_tokens += pt
            stats.candidate_tokens += ct
            stats.total_tokens += tt
            if tt > 0:
                session.record_tokens(tt)
                if session.budget_exceeded is not None:
                    break

            candidates = resp.get("candidates") or []
            if not candidates:
                raise RuntimeError(f"Gemini returned no candidates: {resp}")
            model_content = candidates[0].get("content") or {}
            parts = model_content.get("parts") or []
            if model_content:
                contents.append(model_content)

            fn_calls = [p["functionCall"] for p in parts if isinstance(p, Mapping) and "functionCall" in p]
            if not fn_calls:
                contents.append({
                    "role": "user",
                    "parts": [{
                        "text": (
                            f"You must call {_to_gemini_tool_name(SUBMIT_TOOL_NAME)} "
                            "with your final structured answer."
                        )
                    }],
                })
                continue

            response_parts: list[dict[str, Any]] = []
            for fc in fn_calls:
                g_name = str(fc["name"])
                mcp_name = name_map.get(g_name, g_name)
                args = dict(fc.get("args") or {})
                stats.tool_calls_total += 1
                stats.tool_calls_by_name[mcp_name] = stats.tool_calls_by_name.get(mcp_name, 0) + 1

                mcp_resp = session.call_tool(mcp_name, args)
                extracted = _extract_mcp_payload(mcp_resp)
                if tool_response_formatter is not None and isinstance(extracted, Mapping):
                    extracted = tool_response_formatter(mcp_name, extracted)
                if not isinstance(extracted, Mapping):
                    extracted = {"result": extracted}

                fr: dict[str, Any] = {
                    "name": g_name,
                    "response": {"result": extracted},
                }
                if "id" in fc:
                    fr["id"] = fc["id"]
                response_parts.append({"functionResponse": fr})

                if session.submitted or session.budget_exceeded is not None:
                    break

            if not session.submitted and session.budget_exceeded is None:
                contents.append({"role": "user", "parts": response_parts})

    return _agent, stats


__all__ = [
    "GEMINI_API_BASE",
    "GeminiConfig",
    "LLMRunStats",
    "make_gemini_mcp_agent",
    "sanitize_schema_for_gemini",
]
