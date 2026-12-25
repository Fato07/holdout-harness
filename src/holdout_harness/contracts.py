"""Core contracts for Holdout Eval for Science (v1).

The hierarchy mirrors learningmatter-mit/AtomisticSkills:

    Tools -> Skills -> Workflows  (+ MCP exposure)

but adds what an evaluation harness needs: declared schemas, policy flags,
validation, and structured provenance. Everything here uses the Python
standard library only.
"""

from __future__ import annotations

import abc
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

NAME_RE = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*$")
VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")

_JSON_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
}


class ContractError(ValueError):
    """Raised when a declaration violates a contract."""


class SchemaError(ContractError):
    """Raised when a value does not match a declared JSON-schema subset."""


def validate_schema_decl(schema: Mapping[str, Any], where: str) -> None:
    """Check that a declared schema is a well-formed object schema."""
    if not isinstance(schema, Mapping):
        raise ContractError(f"{where}: schema must be a mapping")
    if schema.get("type", "object") != "object":
        raise ContractError(f"{where}: top-level schema type must be 'object'")
    props = schema.get("properties", {})
    if not isinstance(props, Mapping):
        raise ContractError(f"{where}: 'properties' must be a mapping")
    for key, sub in props.items():
        if not isinstance(sub, Mapping) or sub.get("type") not in _JSON_TYPES:
            raise ContractError(f"{where}: property {key!r} needs a known 'type'")
    for key in schema.get("required", []):
        if key not in props:
            raise ContractError(f"{where}: required key {key!r} is not declared")


def validate_value(value: Any, schema: Mapping[str, Any], where: str = "value") -> None:
    """Validate a JSON-like value against the supported JSON-schema subset."""
    expected = schema.get("type")
    if expected is not None:
        if expected in ("integer", "number") and isinstance(value, bool):
            raise SchemaError(f"{where}: expected {expected}, got boolean")
        if not isinstance(value, _JSON_TYPES[expected]):
            raise SchemaError(f"{where}: expected {expected}, got {type(value).__name__}")
    if "enum" in schema and value not in schema["enum"]:
        raise SchemaError(f"{where}: {value!r} not in enum {schema['enum']!r}")
    if isinstance(value, dict) and expected in ("object", None):
        props = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                raise SchemaError(f"{where}: missing required key {key!r}")
        if schema.get("additionalProperties", True) is False:
            extra = sorted(set(value) - set(props))
            if extra:
                raise SchemaError(f"{where}: unexpected keys {extra}")
        for key, sub in props.items():
            if key in value:
                validate_value(value[key], sub, f"{where}.{key}")
    if expected == "array" and "items" in schema:
        for i, item in enumerate(value):
            validate_value(item, schema["items"], f"{where}[{i}]")


def check_name(name: str, where: str) -> None:
    if not isinstance(name, str) or not NAME_RE.match(name):
        raise ContractError(f"{where}: invalid name {name!r} (lowercase dotted snake_case)")


def check_version(version: str, where: str) -> None:
    if not isinstance(version, str) or not VERSION_RE.match(version):
        raise ContractError(f"{where}: invalid version {version!r} (expected MAJOR.MINOR.PATCH)")


@dataclass(frozen=True)
class Policy:
    """Side-effect and network policy declared by a Tool.

    network:        tool may open network connections.
    writes_files:   tool may create or modify files.
    reads_sealed:   tool is allowed to read sealed material. Only scorer-side
                    tools may set this; such tools can never be agent-visible.
    agent_visible:  tool may be exposed to the evaluated agent through MCP.
    """

    network: bool = False
    writes_files: bool = False
    reads_sealed: bool = False
    agent_visible: bool = True

    def to_dict(self) -> dict[str, bool]:
        return {
            "network": self.network,
            "writes_files": self.writes_files,
            "reads_sealed": self.reads_sealed,
            "agent_visible": self.agent_visible,
        }


@dataclass(frozen=True)
class Tool:
    """An atomic, typed scientific primitive with declared schemas and policy."""

    name: str
    version: str
    description: str
    input_schema: Mapping[str, Any]
    output_schema: Mapping[str, Any]
    fn: Callable[..., Any] = field(compare=False, repr=False)
    domain: str = "core"
    policy: Policy = field(default_factory=Policy)

    def __post_init__(self) -> None:
        check_name(self.name, "tool")
        check_version(self.version, f"tool {self.name}")
        validate_schema_decl(self.input_schema, f"tool {self.name} input_schema")
        validate_schema_decl(self.output_schema, f"tool {self.name} output_schema")
        if not callable(self.fn):
            raise ContractError(f"tool {self.name}: fn must be callable")
        if self.policy.reads_sealed and self.policy.agent_visible:
            raise ContractError(f"tool {self.name}: a sealed-reading tool cannot be agent-visible")

    def call(self, args: Mapping[str, Any]) -> Any:
        """Validate input, run, validate output."""
        if not isinstance(args, Mapping):
            raise SchemaError(f"tool {self.name}: arguments must be an object")
        validate_value(dict(args), self.input_schema, f"{self.name}.args")
        out = self.fn(**dict(args))
        validate_value(out, self.output_schema, f"{self.name}.output")
        return out


@dataclass(frozen=True)
class SkillContext:
    """What a Skill receives: a policy-enforcing tool invoker and the item id."""

    invoke: Callable[[str, Mapping[str, Any]], Any] = field(repr=False)
    item_id: str = ""


@dataclass(frozen=True)
class Skill:
    """A composable domain capability combining Tools with invariants.

    'skill_md' optionally points at an AtomisticSkills-style SKILL.md file
    documenting the skill for agents. 'invariants' are post-conditions on the
    skill output; each returns None on success or an error message.
    """

    name: str
    version: str
    description: str
    tools: tuple[str, ...]
    run: Callable[[SkillContext, Mapping[str, Any]], Mapping[str, Any]] = field(compare=False, repr=False)
    domain: str = "core"
    skill_md: str | None = None
    invariants: tuple[Callable[[Mapping[str, Any]], str | None], ...] = field(
        default=(), compare=False, repr=False
    )

    def __post_init__(self) -> None:
        check_name(self.name, "skill")
        check_version(self.version, f"skill {self.name}")
        if not self.tools:
            raise ContractError(f"skill {self.name}: must declare at least one tool")


@dataclass(frozen=True)
class WorkflowStep:
    skill: str
    name: str = ""


@dataclass(frozen=True)
class Workflow:
    """A pre-registered multi-step evaluation pipeline over benchmark items."""

    name: str
    version: str
    description: str
    steps: tuple[WorkflowStep, ...]
    domain: str = "core"

    def __post_init__(self) -> None:
        check_name(self.name, "workflow")
        check_version(self.version, f"workflow {self.name}")
        if not self.steps:
            raise ContractError(f"workflow {self.name}: must declare at least one step")

    def to_config(self) -> dict[str, Any]:
        """Canonical, hashable description of the workflow configuration."""
        return {
            "name": self.name,
            "version": self.version,
            "domain": self.domain,
            "steps": [{"skill": s.skill, "name": s.name or s.skill} for s in self.steps],
        }


@dataclass(frozen=True)
class EvalItem:
    """An agent-visible benchmark item. Never carries the answer."""

    item_id: str
    subject_id: str
    prompt: str
    inputs: Mapping[str, Any] = field(default_factory=dict)
    split: str = "holdout"


@dataclass(frozen=True)
class EvalResult:
    """The locked output of a workflow for one item."""

    item_id: str
    subject_id: str
    output: Mapping[str, Any]
    provenance: tuple[Mapping[str, Any], ...] = ()
    status: str = "ok"
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "subject_id": self.subject_id,
            "output": dict(self.output),
            "provenance": [dict(p) for p in self.provenance],
            "status": self.status,
            "error": self.error,
        }


@dataclass
class Benchmark:
    """Benchmark material for one domain.

    'items' are agent-visible. 'answer_key' maps item_id to the expected
    answer and is only ever handed to the isolated scorer. 'train_subjects'
    lists subject ids used for train/dev. 'kb_docs' are agent-visible
    knowledge base or fixture documents.
    """

    domain: str
    items: list[EvalItem]
    answer_key: dict[str, Any]
    train_subjects: list[str]
    kb_docs: list[str] = field(default_factory=list)
    workflow: str = ""
    spec_text: str = ""


class DomainPlugin(abc.ABC):
    """Uniform contract every domain plugin implements.

    A plugin registers its Tools, Skills and Workflows, and may provide toy or
    real benchmark material through benchmark(). The core runner never imports
    a domain module directly; it only sees the registry.
    """

    name: str = ""
    version: str = "0.0.0"
    domain: str = ""

    @abc.abstractmethod
    def register(self, registry: Any) -> None:
        """Register tools, skills and workflows into the registry."""

    def benchmark(self) -> Benchmark | None:
        """Optional synthetic benchmark used by tests and the demo."""
        return None


def load_skill_md(path: str | Path) -> dict[str, Any]:
    """Parse the minimal YAML frontmatter of a SKILL.md file (stdlib only).

    Supports 'key: value' lines and inline lists '[a, b]'. Returns
    {'frontmatter': {...}, 'body': '...'}.
    """
    text = Path(path).read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        raise ContractError(f"{path}: SKILL.md must start with YAML frontmatter")
    end = text.find("\n---", 4)
    if end == -1:
        raise ContractError(f"{path}: unterminated frontmatter")
    fm: dict[str, Any] = {}
    for line in text[4:end].splitlines():
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, _, raw = line.partition(":")
        raw = raw.strip()
        if raw.startswith("[") and raw.endswith("]"):
            fm[key.strip()] = [v.strip().strip("'\"") for v in raw[1:-1].split(",") if v.strip()]
        else:
            fm[key.strip()] = raw.strip("'\"")
    for required in ("name", "description"):
        if required not in fm:
            raise ContractError(f"{path}: frontmatter missing {required!r}")
    return {"frontmatter": fm, "body": text[end + 4 :].lstrip("\n")}


def iter_strings(value: Any) -> Iterable[str]:
    """Yield every string nested inside a JSON-like value (including dict keys)."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for k, v in value.items():
            if isinstance(k, str):
                yield k
            yield from iter_strings(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from iter_strings(v)
