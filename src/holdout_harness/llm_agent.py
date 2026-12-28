"""Stdlib-only LLM MCP agent adapters for Holdout Eval for Science.

Drives any domain plugin through `run_agent_eval` and `AgentSession` using
either:
1. Gemini's native function-calling REST API (`make_gemini_mcp_agent`),
   preserving Gemini 3.x `thoughtSignature` and `id` fields on tool calls, or
2. Any OpenAI-compatible chat-completions API (`make_openai_compat_mcp_agent`),
   such as Hugging Face Router (`https://router.huggingface.co/v1`), recording
   exact token usage and tool-call statistics with zero external dependencies.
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
OPENAI_COMPAT_DEFAULT_BASE_URL = "https://router.huggingface.co/v1"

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


@dataclass(frozen=True)
class OpenAICompatConfig:
    model: str
    base_url: str = OPENAI_COMPAT_DEFAULT_BASE_URL
    api_key_env: str = "HF_TOKEN"
    temperature: float = 0.0
    max_tokens: int = 2048
    max_turns: int = 10
    timeout_sec: float = 60.0
    max_retries: int = 5
    base_retry_delay_sec: float = 2.0
    min_request_interval_sec: float = 0.0
    extra_headers: tuple[tuple[str, str], ...] = ()


def sanitize_schema_for_openai(schema: Mapping[str, Any] | None) -> dict[str, Any]:
    """Convert a JSON Schema dict into a clean OpenAI function-calling schema."""
    if not schema or not isinstance(schema, Mapping):
        return {"type": "object", "properties": {}}

    raw_type = schema.get("type")
    if isinstance(raw_type, list):
        raw_type = next((t for t in raw_type if t != "null"), "string")
    o_type = str(raw_type).lower() if raw_type else "object"
    if o_type not in _TYPE_MAP:
        o_type = "object"

    out: dict[str, Any] = {"type": o_type}
    if "description" in schema and isinstance(schema["description"], str):
        out["description"] = schema["description"]
    if "enum" in schema and isinstance(schema["enum"], list):
        out["enum"] = list(schema["enum"])

    if o_type == "object":
        props = schema.get("properties")
        if isinstance(props, Mapping):
            out["properties"] = {
                str(k): sanitize_schema_for_openai(v if isinstance(v, Mapping) else {})
                for k, v in props.items()
            }
        else:
            out["properties"] = {}
        req = schema.get("required")
        if isinstance(req, list) and req:
            out["required"] = [str(x) for x in req]
        if "additionalProperties" in schema and isinstance(schema["additionalProperties"], bool):
            out["additionalProperties"] = schema["additionalProperties"]
    elif o_type == "array":
        items = schema.get("items")
        out["items"] = sanitize_schema_for_openai(items if isinstance(items, Mapping) else {"type": "string"})

    return out


def _default_openai_compat_transport(config: OpenAICompatConfig, stats: LLMRunStats) -> TransportCallable:
    api_key = os.environ.get(config.api_key_env, "")
    if not api_key:
        raise RuntimeError(f"Environment variable {config.api_key_env} is not set.")

    base = config.base_url.rstrip("/")
    url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
    last_call_ts = [0.0]

    def _call(model: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "holdout-harness/0.1",
        }
        for k, v in config.extra_headers:
            headers[str(k)] = str(v)

        for attempt in range(config.max_retries + 1):
            if config.min_request_interval_sec > 0:
                elapsed = time.monotonic() - last_call_ts[0]
                if elapsed < config.min_request_interval_sec:
                    time.sleep(config.min_request_interval_sec - elapsed)

            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            last_call_ts[0] = time.monotonic()
            try:
                with urllib.request.urlopen(req, timeout=config.timeout_sec) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="replace")[:400]
                if exc.code in (429, 500, 502, 503, 504) and attempt < config.max_retries:
                    stats.retries += 1
                    delay = config.base_retry_delay_sec * (2 ** attempt)
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    if retry_after:
                        try:
                            delay = max(delay, float(retry_after))
                        except ValueError:
                            pass
                    time.sleep(delay)
                    continue
                raise RuntimeError(f"OpenAI-compat HTTP {exc.code}: {err_body}") from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                if attempt < config.max_retries:
                    stats.retries += 1
                    delay = config.base_retry_delay_sec * (2 ** attempt)
                    time.sleep(delay)
                    continue
                raise RuntimeError(f"OpenAI-compat network error: {exc}") from exc

        raise RuntimeError("OpenAI-compat request exhausted retries")

    return _call


def _parse_openai_tool_args(raw_args: Any) -> tuple[dict[str, Any] | None, str | None]:
    if raw_args is None or raw_args == "":
        return {}, None
    if isinstance(raw_args, Mapping):
        return dict(raw_args), None
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
        except Exception as exc:
            return None, f"Invalid JSON arguments: {exc}"
        if not isinstance(parsed, Mapping):
            return None, "Tool arguments JSON must be an object."
        return dict(parsed), None
    return None, f"Unsupported tool arguments type: {type(raw_args).__name__}"


def make_openai_compat_mcp_agent(
    *,
    config: OpenAICompatConfig,
    system_prompt: str,
    submit_answer_schema: Mapping[str, Any] | None = None,
    tool_response_formatter: ToolFormatterCallable | None = None,
    transport: TransportCallable | None = None,
) -> tuple[AgentCallable, LLMRunStats]:
    """Build an AgentCallable that drives an MCP AgentSession via OpenAI-compatible chat completions."""
    stats = LLMRunStats(model_requested=config.model)
    call_api = transport or _default_openai_compat_transport(config, stats)

    def _agent(item: EvalItem, session: AgentSession) -> None:
        listing = session.list_tools()["tools"]
        name_map: dict[str, str] = {}
        tools_spec: list[dict[str, Any]] = []

        for tool in listing:
            mcp_name = str(tool["name"])
            o_name = _to_gemini_tool_name(mcp_name)
            name_map[o_name] = mcp_name
            schema = tool.get("inputSchema") or {"type": "object"}
            if mcp_name == SUBMIT_TOOL_NAME and submit_answer_schema is not None:
                schema = {
                    "type": "object",
                    "properties": {"answer": dict(submit_answer_schema)},
                    "required": ["answer"],
                }
            tools_spec.append({
                "type": "function",
                "function": {
                    "name": o_name,
                    "description": str(tool.get("description", "")),
                    "parameters": sanitize_schema_for_openai(schema),
                },
            })

        user_msg = (
            f"Holdout item_id: {item.item_id}\n"
            f"Inputs: {json.dumps(dict(item.inputs), sort_keys=True)}\n"
            f"Task: {item.prompt}\n"
            f"Use the available offline tools and submit your final answer with "
            f"{_to_gemini_tool_name(SUBMIT_TOOL_NAME)}."
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ]

        for _ in range(config.max_turns):
            if session.submitted or session.budget_exceeded is not None:
                break

            payload: dict[str, Any] = {
                "model": config.model,
                "messages": messages,
                "tools": tools_spec,
                "tool_choice": "auto",
                "temperature": config.temperature,
                "max_tokens": config.max_tokens,
            }

            resp = call_api(config.model, payload)
            stats.api_calls += 1

            mv = resp.get("model")
            if isinstance(mv, str) and mv and mv not in stats.model_versions_seen:
                stats.model_versions_seen.append(mv)

            usage = resp.get("usage") or {}
            pt = int(usage.get("prompt_tokens", 0) or 0)
            ct = int(usage.get("completion_tokens", 0) or 0)
            tt = int(usage.get("total_tokens", pt + ct) or 0)
            stats.prompt_tokens += pt
            stats.candidate_tokens += ct
            stats.total_tokens += tt
            if tt > 0:
                session.record_tokens(tt)
                if session.budget_exceeded is not None:
                    break

            choices = resp.get("choices") or []
            if not choices:
                raise RuntimeError(f"OpenAI-compat returned no choices: {resp}")
            assistant_msg = dict(choices[0].get("message") or {})
            tool_calls = list(assistant_msg.get("tool_calls") or [])

            recorded_msg: dict[str, Any] = {
                "role": "assistant",
                "content": assistant_msg.get("content"),
            }
            if tool_calls:
                recorded_msg["tool_calls"] = tool_calls
            if "reasoning_content" in assistant_msg and assistant_msg["reasoning_content"] is not None:
                recorded_msg["reasoning_content"] = assistant_msg["reasoning_content"]
            messages.append(recorded_msg)

            if not tool_calls:
                messages.append({
                    "role": "user",
                    "content": (
                        f"You must call {_to_gemini_tool_name(SUBMIT_TOOL_NAME)} "
                        "with your final structured answer."
                    ),
                })
                continue

            for idx, tc in enumerate(tool_calls):
                tc_id = str(tc.get("id") or f"call_{stats.api_calls}_{idx}")
                fn_obj = tc.get("function") or {}
                o_name = str(fn_obj.get("name", ""))
                mcp_name = name_map.get(o_name, o_name)
                args, parse_err = _parse_openai_tool_args(fn_obj.get("arguments"))

                if parse_err is not None or args is None:
                    extracted: Any = {"error": parse_err or "Invalid tool arguments"}
                else:
                    stats.tool_calls_total += 1
                    stats.tool_calls_by_name[mcp_name] = stats.tool_calls_by_name.get(mcp_name, 0) + 1
                    mcp_resp = session.call_tool(mcp_name, args)
                    extracted = _extract_mcp_payload(mcp_resp)
                    if tool_response_formatter is not None and isinstance(extracted, Mapping):
                        extracted = tool_response_formatter(mcp_name, extracted)

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": o_name,
                    "content": json.dumps(extracted, sort_keys=True),
                })

                if session.submitted or session.budget_exceeded is not None:
                    break

    return _agent, stats


def make_mcp_agent(
    *,
    config: GeminiConfig | OpenAICompatConfig,
    system_prompt: str,
    submit_answer_schema: Mapping[str, Any] | None = None,
    tool_response_formatter: ToolFormatterCallable | None = None,
    transport: TransportCallable | None = None,
) -> tuple[AgentCallable, LLMRunStats]:
    """Dispatch to Gemini or OpenAI-compatible MCP agent adapter by config type."""
    if isinstance(config, OpenAICompatConfig):
        return make_openai_compat_mcp_agent(
            config=config,
            system_prompt=system_prompt,
            submit_answer_schema=submit_answer_schema,
            tool_response_formatter=tool_response_formatter,
            transport=transport,
        )
    return make_gemini_mcp_agent(
        config=config,
        system_prompt=system_prompt,
        submit_answer_schema=submit_answer_schema,
        tool_response_formatter=tool_response_formatter,
        transport=transport,
    )


__all__ = [
    "GEMINI_API_BASE",
    "OPENAI_COMPAT_DEFAULT_BASE_URL",
    "GeminiConfig",
    "LLMRunStats",
    "OpenAICompatConfig",
    "make_gemini_mcp_agent",
    "make_mcp_agent",
    "make_openai_compat_mcp_agent",
    "sanitize_schema_for_gemini",
    "sanitize_schema_for_openai",
]
