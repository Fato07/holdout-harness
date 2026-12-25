# Holdout Eval for Science: v1 architecture spec

Status: v1 draft for internal review (24 Dec 2026, Europe/Tallinn). Local prototype only: nothing published, deployed or pushed.

## 1. Purpose

Holdout Eval for Science is an open, domain-agnostic harness for leakage-proof evaluation of scientific agents. It generalises the rules already used by Holdout Eval (lock the plan first, freeze knowledge before the cutoff, seal keys and score once, report limits) from one benchmark family to any scientific domain, and it makes the integrity checks automatic rather than manual.

Design goals:

- One pre-registered runner for genomics, biosecurity, neuroscience/EEG, chemistry/materials and future domains.
- Agents only ever see allowlisted, offline, read-only capabilities through a policy-enforcing MCP layer.
- Sealed material (answer keys, split ids) is represented in public artifacts only by SHA-256 hashes.
- Every gate fails closed: a failed check aborts the run before scoring.

## 2. Sources that shaped the design

- learningmatter-mit/AtomisticSkills 2.0.0 (commit 5a870a5, 9 Dec 2026): hierarchical Tools -> Skills -> Workflows.
  - Tools: strictly typed Python functions exposed through FastMCP servers in src/mcp_server (one server per backend, e.g. mace, matgl, base_tools), plus skill-specific helper scripts. Convention: MCP tools return clean JSON.
  - Skills: 133 directories under skills/, each with a SKILL.md carrying YAML frontmatter (name, description, metadata.category, metadata.venv), instructions, scripts/ and examples/. Skills are flexible tutorials; the agent orchestrates and converts data between steps.
  - Workflows: Markdown files with a description frontmatter under .agents/workflows/ (9 workflows), governed by .agents/rules/workflow-standards.md. Workflows declare stage contracts for provenance (inputs.json with checksums, params.json, survivors.csv, rejected.csv with reason codes, manifest.json) and require escalation instead of silent auto-repair.
- Team science skills review notes: live database and literature skills can look up a case's own publication, so an evaluated agent must run against frozen snapshots with lookup paths blocked. This motivates offline-by-default tool policy.
- Existing Holdout Eval work: frozen pre-registrations recorded as .sha256 files with lock timestamps, filed amendments that never edit frozen files, a hash-chained freeze ledger (canonical JSON with sorted keys, prev_entry_sha256 and entry_sha256), a draft agent-track trace schema that binds every run to prereg_sha256 and requires provider web tools disabled, and a leakage classifier that labels runs before the key is opened. The public Holdout Eval page states the four rules: lock the plan first, freeze the database, seal keys and score once, show intervals and limits.

## 3. Core hierarchy: Tools -> Skills -> Workflows + MCP

| Layer | Definition | Contract in code |
|---|---|---|
| Tools | Atomic, typed scientific primitives (sequence or variant lookup, screening check, EEG feature extractor, MLIP or docking call) with declared input and output schemas and policy flags. | contracts.Tool: name, version, input_schema, output_schema, fn, domain, Policy(network, writes_files, reads_sealed, agent_visible). Input and output are validated on every call. |
| Skills | Composable domain capabilities combining one or more Tools with domain invariants and structured provenance. Documented for agents by an AtomisticSkills-style SKILL.md. | contracts.Skill: tools tuple, run(ctx, state), invariants, optional skill_md path. ctx.invoke goes through the MCP adapter policy. |
| Workflows | Pre-registered multi-step evaluation pipelines orchestrating Skills across benchmark items under holdout isolation. | contracts.Workflow: ordered WorkflowStep list; to_config() is the canonical, hashed workflow configuration. |
| MCP layer | Thin adapter exposing registered Tools to evaluated agents while enforcing allowlists, offline and read-only constraints, sealed-path boundaries and full audit logging. | mcp_adapter.MCPAdapter: list_tools() returns MCP tools/list descriptors; call_tool() implements tools/call and logs every call. |

Difference from AtomisticSkills: its skills are prose tutorials with no fixed I/O, which suits open-ended research. For evaluation we keep the SKILL.md documentation format but add an executable skill body, declared tool dependencies and invariants, so a workflow is reproducible and hashable.

## 4. Integrity layer

### 4.1 Pre-registration hash manifest

integrity.PreRegistrationManifest (schema holdout-eval-prereg-manifest/1.0) locks, before any run:

- benchmark_spec_sha256: hash of the benchmark spec text.
- workflow_config_sha256: hash of the canonical workflow configuration.
- components: for each tool, skill and workflow reachable from the workflow, its version, source hash, domain and policy; plus each plugin's version; plus skill_md_sha256 when a SKILL.md is attached.
- sealed_split: holdout_item_ids_sha256, holdout_subject_ids_sha256, train_subject_ids_sha256, answer_key_sha256, n_holdout_items. Only hashes and a count; no ids or answers.
- allowed_tools: the MCP allowlist for the run.
- manifest_sha256: hash of the canonical body, the lock value recorded alongside the manifest.

Verification recomputes every field and lists mismatches. It runs pre-run and post-run. Loading a manifest file re-checks manifest_sha256, so edits to the file are detected.

### 4.2 Built-in integrity checks

| Check | Module | What it detects | Reported as |
|---|---|---|---|
| KB-leakage check | checks.kb_leakage | Agent-visible knowledge base, retrieval corpus or tool fixture containing holdout answer strings, holdout item or subject identifiers, or verbatim holdout fragments (runs of N consecutive normalised words, default 8). Normalisation: NFKC, casefold, punctuation collapsed. Identifiers match on token boundaries. | findings with doc id, kind and secret_sha256 (never the secret) |
| Plain-text answer-diff check | checks.answer_diff | Answer-revealing surface cues: answer string present in the prompt, sealed reference text overlapping the prompt, correct option uniquely longest or shortest by a margin, correct option with unique formatting (case, markup, punctuation, whitespace), label-like markers in option fields (e.g. SPIKED), and dataset-level positional cues (correct option at one position far above chance). | findings with item id and cue kind |
| Train/test subject-overlap check | checks.subject_overlap | Entity, subject, patient, molecule or sample id overlap between train or dev and holdout, including overlap hidden by alias maps, plus duplicate holdout subjects. | findings with kind and subject_sha256 |
| Pre-registration hash manifest | integrity.verify_manifest | Any change to spec, workflow config, component versions or sources, allowlist, split hashes or answer key hash, checked pre-run and post-run. | list of mismatched fields |

Supporting checks: answer-key path isolation (integrity.check_path_isolation) resolves symlinks with realpath and fails if a sealed path is inside an agent-visible root, an agent-visible root is inside a sealed directory, or a symlink under an agent-visible root points into sealed material. The tamper-evident trace (integrity.AuditTrace, verify_trace) is a JSONL hash chain; edits, deletions and reordering break verification, and the final head is recorded in the report.

### 4.3 Run lifecycle

1. Pre-register: build and write the manifest; record manifest_sha256.
2. Pre-run gates: manifest verification, path isolation, subject overlap, KB leakage, answer diff. Any failure gives status aborted_pre_run; no item is executed.
3. Execution: for each holdout item (split must be holdout), run the workflow steps. Skills call tools only via the adapter. Only the declared answer field is kept in the result. Each step records skill name, version, tool call count and output hash as provenance.
4. Lock outputs: write outputs.json and hash it before scoring.
5. Post-run gates: manifest re-verification and trace chain verification. Failure gives aborted_post_run and no scoring.
6. Isolated scoring: re-hash the locked outputs, then call the scorer with locked results and the answer key. The scorer returns aggregates only.

## 5. Domain plugin contract

A domain plugs in by subclassing contracts.DomainPlugin:

- class attributes name, version (MAJOR.MINOR.PATCH), domain.
- register(registry): register its Tools, then Skills (which must reference registered tools), then Workflows (which must reference registered skills). Optionally attach SKILL.md files.
- benchmark() (optional): return Benchmark(domain, items, answer_key, train_subjects, kb_docs, workflow, spec_text).

Rules:

- Names are lowercase dotted snake_case, prefixed by domain (e.g. genomics.gc_content).
- Every tool declares schemas and a Policy. Tools with reads_sealed can never be agent-visible. Tools with agent_visible=False can be used by runner-side skills but are never listed to agents.
- The registry rejects duplicates, dangling references and missing SKILL.md files.
- The core runner never imports domain modules; it only sees the registry. Plugins are loaded by the caller (see plugins.load_builtin_plugins).

Reference plugins (synthetic toy data only): plugins/genomics.py, plugins/biosecurity.py, plugins/neuro_eeg.py, plugins/chemistry_materials.py, each with a SKILL.md under plugins/skills/<domain>/. The biosecurity toy screening tool is marked not agent-visible; chemistry includes networked and file-writing placeholder tools to exercise offline and read-only policy.

## 6. Directory layout

    holdout_harness/
      ARCHITECTURE.md            this spec
      README.md                  quick start
      pyproject.toml             stdlib-only package; pytest for tests
      examples/run_demo.py       runs all four toy domains through the runner
      src/holdout_harness/
        __init__.py
        contracts.py             Tool, Skill, Workflow, DomainPlugin, EvalItem, EvalResult, Benchmark, schema validation, SKILL.md parser
        registry.py              Registry with policy and version metadata
        integrity.py             manifest, hashing, path isolation, JSONL audit trace
        checks/                  kb_leakage, answer_diff, subject_overlap, shared result and normalisation
        runner.py                HoldoutRunner, preregister, RunConfig, RunReport, exact_match_scorer
        mcp_adapter.py           MCP descriptor export and policy-enforcing dispatcher
        plugins/                 four reference domain plugins and SKILL.md files
      tests/                     test_integrity.py, test_runner.py, test_mcp_adapter.py, test_plugins.py

## 7. Core design decisions

1. Standard library only at runtime. Python 3.13 is available; pydantic and the MCP SDK are not installed, so schemas use a small JSON-schema subset validator and the MCP adapter speaks MCP shapes without the SDK.
2. Skills are executable and documented. SKILL.md stays the agent-facing description; the Python skill body makes evaluation deterministic and hashable.
3. Policy lives on tools, enforcement lives in one place. The adapter enforces allowlist, visibility, offline, read-only and sealed-path rules for both agent calls and skill calls, and logs all of them.
4. Sealed data appears only as hashes in manifests, findings and reports. Checks report secret_sha256 rather than matched text.
5. Fail closed and score once. Pre-run and post-run gates bracket execution; outputs are locked and hashed before the scorer sees them.
6. Tamper evidence follows the existing freeze ledger: canonical JSON and a prev/entry hash chain.
7. Domain neutrality through the plugin contract; all benchmark specifics (items, keys, KB, workflow name) come from the plugin.

## 8. Limitations of v1

- The reference workflows are deterministic skill pipelines. Driving an external LLM agent through the MCP adapter (agent loop, budgets, step limits) is not built yet.
- The adapter is in-process. It does not yet serve MCP over stdio or HTTP, and it does not sandbox tool code at the OS level.
- Leakage checks are lexical. Paraphrase, translation or encoded leakage is out of scope for v1.
- Tool arguments are logged as-is; callers must not pass secrets as arguments.
- Component hashes use Python source where available; installed package versions and container digests are not yet recorded.

## 9. Next build steps

1. Agent entrypoint: let an external agent answer items through MCPAdapter (tools/list, tools/call) instead of running reference skills, with step and token budgets and an answer submission tool.
2. Real MCP transport: optional stdio server wrapping MCPAdapter (MCP SDK only if approved), keeping the zero-dependency core.
3. Snapshot manifests: extend components with data snapshot hashes, package versions and container digests, matching the team's freeze manifest practice.
4. Domain metrics: pluggable scorers (ranking metrics, calibration, confidence intervals) returning aggregates only.
5. Stronger leakage checks: near-duplicate detection (shingles with similarity thresholds), identifier alias lists per domain, and scanning of tool outputs during runs.
6. Real domain adapters: wrap frozen local snapshots for genomics and other domains behind offline tools, after review and without touching frozen files.
7. Timestamping hook: optional external timestamp of manifest_sha256, only with explicit approval.
