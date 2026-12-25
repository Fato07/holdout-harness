# Holdout Eval for Science (v1)

Leakage-proof, domain-agnostic evaluation harness for scientific agents built on a hierarchical `Tools -> Skills -> Workflows + MCP` architecture. See `ARCHITECTURE.md` for the v1 design spec.

## Built-in Integrity Gates

Every holdout run executes pre-run and post-run gates before and after the agent runs:

- **KB-leakage check** (`checks.kb_leakage`): rejects knowledge-base documents containing holdout answers, fragments, or blinded provenance tokens.
- **Plain-text answer-diff check** (`checks.answer_diff`): rejects prompts that leak answer strings or trivial multiple-choice giveaways.
- **Train/test subject-overlap check** (`checks.subject_overlap`): enforces disjointness across train, dev, and holdout subjects.
- **Pre-registration hash manifest** (`integrity.PreRegistrationManifest`): SHA-256 commits workflow, spec, items, answer key, and tool policy before execution and verifies immutability post-run.
- **Answer-key path isolation & tamper-evident trace**: seals answer keys and provenance paths outside `agent_visible_roots`, enforces offline blocking of remote MCP lookup tools, and chains every tool call in a hash-linked JSONL trace.
- **Domain-specific leakage checks**: `checks.structure_leakage` (`docking_v1`), `checks.genomics_leakage` (`genomics_replay_v1`), and `checks.neuro_split_leakage` + `checks.neuro_agent_visible` (`neuro_eeg_v1`).

## v1 Audited Domains

All three v1 domains run offline on CPU with deterministic, bit-exact replay and independent audit verification:

| Domain | Task & Scope | Verified Reference Score | Shortcut Resistance | Negative Controls | Replay `outputs_sha256` |
| --- | --- | --- | --- | --- | --- |
| `docking_v1` | 3 blinded post-cutoff (`>= 2026-10-01`) crystal protein-ligand targets redocked with AutoDock Vina + PoseBusters (`cpu=4, seed=42, exhaustiveness=4`) | `both_pass_rate = 1.0` (3/3), `rmsd_pass_rate = 1.0`, `pb_pass_rate = 1.0`, `mean_rmsd_angstrom = 1.3312`, `errors = 0` | Offline remote PDB lookup blocked; path traversal blocked | 8/8 scorer negative controls rejected; structure-leakage token gate verified | `33d5f1db43ce9ee9eaddf645190e37305ee6337736fc41b4402a9a763e2265ab` |
| `genomics_replay_v1` | 4 blinded post-cutoff public rare-disease cases (10-gene panels with ultra-rare `af=0.0` high-impact decoys, offline HPO snapshot) | `top1_acc = 1.0` (4/4), `top3_acc = 1.0`, `mrr = 1.0`, `errors = 0` | `min_af_only = 1/4`, `variant_score_only = 1/4`, `phenotype_only = 3/4` clean (vs `4/4` combined) | 9/9 scorer negative controls rejected; 2/2 leakage controls caught (`kb_leakage`: 7 findings, `hpo_snapshot_delta`: 10 findings) | `740e11158a27a132dd3ee1d78ffbdfbf05d758ed9e76476eebe59d19d69f4a88` |
| `neuro_eeg_v1` | Synthetic split-integrity and 4-channel (`F3, F4, O1, O2`) spectral-spatial topography classification (64 train epochs / 8 subjects vs 32 test epochs / 4 unseen subjects) | `accuracy = 0.96875` (31/32), `macro_f1 = 0.968627`, `errors = 0` | All 21 shortcuts `<= 0.50` (`raw_amplitude_1nn = 0.375`, `raw_16d_cosine_1nn = 0.46875`, `zero_shot_frontal_dom_band = 0.46875`, `max_single_ch_raw_argmax = 0.4375`, `max_single_ch_raw_1nn = 0.4375`, `max_single_ch_norm_1nn = 0.50`) | 6/6 scorer negative controls rejected; 4/4 split negative controls abort pre-run with `agent_invocations = 0` | `79c9d30555df674348cf7b9dd1b0a94b5b49a2dc73c915e3d131c2791491a095` |

## Caveats & Scope Boundaries

- **`genomics_replay_v1` HPO snapshot freeze:** The offline HPO snapshot (`hpo_snapshot_pre_cutoff.json`, 40 genes) was captured on 24 Dec 2026 (`2026-12-24T03:46:54Z`) via the public JAX HPO API relying on curation lag (verified clean of the 4 Dec 2026 case-report PMIDs), rather than a pre-Dec-1 archive freeze. Public documentation and summaries omit raw case IDs, answer genes, and private dataset names.
- **`neuro_eeg_v1` benchmark type:** Explicitly labeled `synthetic_split_integrity_and_spectral_spatial`. It validates subject/alias/session/recording/content-hash/chronological/window-overlap/secondary-variant integrity gates and cross-channel spectral-spatial normalization on synthetic 4-channel band-power epochs (`0/8` test sessions are 1-per-class permutations, and `session_id`/`recording_id`/`start_sec`/`end_sec` are stripped from `agent_visible/test_epochs.json`). Real public EEG waveforms are deferred to a separate v2 track.
- **`docking_v1` runtime environment:** Core harness tests and stdlib demos require only Python 3.11+ standard library and `pytest`. `docking_v1` requires the local CPU venv (`.venv-docking` with `vina`, `openbabel-wheel`, `rdkit`, and `posebusters`); when using both `openbabel` and `rdkit`/`vina` in the same Python process, import `from openbabel import pybel` first.
- **Sealed artifacts:** Answer keys, unblinded provenance, and candidate fixtures live under `data/*/sealed/` and `fixtures/` (excluded via `.gitignore`) and are enforced as sealed paths by the runner.

## Reproduction Commands

Run the unified v1 runner across all three domains and write `artifacts/v1_demo_summary.json`:

```bash
PYTHONPATH=src .venv-docking/bin/python examples/run_all_v1_demos.py
```

Run the full test suite (64 tests across core harness, stdlib reference plugins, and all three v1 domains):

```bash
PYTHONPATH=src .venv-docking/bin/pytest -q
```

Run individual domain demos:

```bash
PYTHONPATH=src .venv-docking/bin/python examples/run_docking_demo.py
PYTHONPATH=src .venv-docking/bin/python examples/run_genomics_demo.py
PYTHONPATH=src .venv-docking/bin/python examples/run_neuro_demo.py
PYTHONPATH=src python3 examples/run_demo.py
```
