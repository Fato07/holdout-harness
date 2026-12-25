# Holdout Eval for Science (v1 + v2)

Domain-agnostic evaluation harness for scientific agents with pre-registered SHA-256 manifests, sealed answer-key path isolation, offline remote-tool blocking, tamper-evident traces, and domain-specific leakage and split-integrity checks, built on a hierarchical `Tools -> Skills -> Workflows + MCP` architecture. See `ARCHITECTURE.md` for the v1 design spec.

## Built-in Integrity Gates

Every holdout run executes pre-run and post-run gates before and after the agent runs:

- **KB-leakage check** (`checks.kb_leakage`): rejects knowledge-base documents containing holdout answers, fragments, or blinded provenance tokens.
- **Plain-text answer-diff check** (`checks.answer_diff`): rejects prompts that leak answer strings or trivial multiple-choice giveaways.
- **Train/test subject-overlap check** (`checks.subject_overlap`): enforces disjointness across train, dev, and holdout subjects.
- **Pre-registration hash manifest** (`integrity.PreRegistrationManifest`): SHA-256 commits workflow, spec, items, answer key, and tool policy before execution and verifies immutability post-run.
- **Answer-key path isolation & tamper-evident trace**: seals answer keys and provenance paths outside `agent_visible_roots`, enforces offline blocking of remote MCP lookup tools, and chains every tool call in a hash-linked JSONL trace.
- **Domain-specific leakage checks**: `checks.structure_leakage` (`docking_v1`), `checks.genomics_leakage` (`genomics_replay_v1`, `genomics_replay_v2`), and `checks.neuro_split_leakage` + `checks.neuro_agent_visible` (`neuro_eeg_v1`, `neuro_eeg_v2`).

## v1 Audited Domains

All three v1 domains run offline on CPU with deterministic, bit-exact replay and independent audit verification:

| Domain | Task & Scope | Verified Reference Score | Shortcut Resistance | Negative Controls | Replay `outputs_sha256` |
| --- | --- | --- | --- | --- | --- |
| `docking_v1` | 3 blinded post-cutoff (`>= 2026-10-01`) crystal protein-ligand targets redocked with AutoDock Vina + PoseBusters (`cpu=4, seed=42, exhaustiveness=4`) | `both_pass_rate = 1.0` (3/3), `rmsd_pass_rate = 1.0`, `pb_pass_rate = 1.0`, `mean_rmsd_angstrom = 1.3312`, `errors = 0` | Offline remote PDB lookup blocked; path traversal blocked | 8/8 scorer negative controls rejected; structure-leakage token gate verified | `33d5f1db43ce9ee9eaddf645190e37305ee6337736fc41b4402a9a763e2265ab` |
| `genomics_replay_v1` | 4 blinded post-cutoff public rare-disease cases (10-gene panels with ultra-rare `af=0.0` high-impact decoys, offline HPO snapshot) | `top1_acc = 1.0` (4/4), `top3_acc = 1.0`, `mrr = 1.0`, `errors = 0` | `min_af_only = 1/4`, `variant_score_only = 1/4`, `phenotype_only = 3/4` clean (vs `4/4` combined) | 9/9 scorer negative controls rejected; 2/2 leakage controls caught (`kb_leakage`: 7 findings, `hpo_snapshot_delta`: 10 findings) | `740e11158a27a132dd3ee1d78ffbdfbf05d758ed9e76476eebe59d19d69f4a88` |
| `neuro_eeg_v1` | Synthetic split-integrity and 4-channel (`F3, F4, O1, O2`) spectral-spatial topography classification (64 train epochs / 8 subjects vs 32 test epochs / 4 unseen subjects) | `accuracy = 0.96875` (31/32), `macro_f1 = 0.968627`, `errors = 0` | All 21 shortcuts `<= 0.50` (`raw_amplitude_1nn = 0.375`, `raw_16d_cosine_1nn = 0.46875`, `zero_shot_frontal_dom_band = 0.46875`, `max_single_ch_raw_argmax = 0.4375`, `max_single_ch_raw_1nn = 0.4375`, `max_single_ch_norm_1nn = 0.50`) | 6/6 scorer negative controls rejected; 4/4 split negative controls abort pre-run with `agent_invocations = 0` | `79c9d30555df674348cf7b9dd1b0a94b5b49a2dc73c915e3d131c2791491a095` |

## v2 Audited Domains

Both v2 domains extend the harness with real public EEG waveforms and an expanded post-cutoff rare-disease genomics panel, verified offline with 2x bit-exact replay:

| Domain | Task & Scope | Verified Reference Score | Shortcut Resistance | Negative Controls | Replay `outputs_sha256` |
| --- | --- | --- | --- | --- | --- |
| `neuro_eeg_v2` | Real public PhysioNet Sleep-EDF Expanded v1.0.0 (`sleep-cassette`, night 1, ODC-By 1.0): 3 channels (`Fpz_Cz`, `Pz_Oz`, `EOG_h`), 8 train subjects (310 epochs) vs 4 chronologically disjoint test subjects (160 epochs, 4 sleep stages) | `accuracy = 0.8125` (130/160), `macro_f1 = 0.811274`, `errors = 0` | `majority = 0.2500`, `EOG_h 1-NN = 0.4375`, `Fpz_Cz 1-NN = 0.63125`, `raw_amplitude_1nn = 0.64375`, `rel_15d_1nn = 0.6875`, `Pz_Oz 5D rel 1-NN = 0.7750`, `Pz_Oz 5D rel z5-NN = 0.75625` (margin underpowered at `n = 160`, `p > 0.34`) | `subject_id` stripped (`0` occurrences, `214` forbidden tokens checked); 4/4 split controls abort pre-run (`agent_invocations = 0`); 8/8 scorer controls rejected | `a5d234c4c98c319e6b7a623af8619affcfbdccea598d80993689043676e0ccfa` |
| `genomics_replay_v2` | 10 blinded post-`2026-12-01` open-access rare-disease cases (10-gene panels, 91-gene offline HPO curation-lag snapshot `hpo_snapshot_curation_lag.json`) | `top1_acc = 1.0` (10/10), `top3_acc = 1.0`, `mrr = 1.0`, `errors = 0` | `min_af = 0.10`, `variant_score_only = 0.10` (ascending tie-break), `phenotype_only = 0.40` clean vs `0.90` leaked (`+0.50` inflation) | 2/2 leakage controls abort pre-run (`agent_invocations = 0`, `own_paper_kb_leakage` and `hpo_leaked_delta_snapshot`); offline remote tools blocked; scorer anti-gaming controls rejected | `0d9f2b9e0aa3f19d4740eaad7b6d2d662b58137f11da81e3def9e99afed30cd9` |

## Caveats & Scope Boundaries

- **`genomics_replay_v1` HPO snapshot freeze:** The offline HPO snapshot (`hpo_snapshot_pre_cutoff.json`, 40 genes) was captured on 24 Dec 2026 (`2026-12-24T03:46:54Z`) via the public JAX HPO API relying on curation lag (verified clean of the 4 Dec 2026 case-report PMIDs), rather than a pre-Dec-1 archive freeze. Public documentation and summaries omit raw case IDs, answer genes, and private dataset names.
- **`neuro_eeg_v1` benchmark type:** Explicitly labeled `synthetic_split_integrity_and_spectral_spatial`. It validates subject/alias/session/recording/content-hash/chronological/window-overlap/secondary-variant integrity gates and cross-channel spectral-spatial normalization on synthetic 4-channel band-power epochs (`0/8` test sessions are 1-per-class permutations, and `session_id`/`recording_id`/`start_sec`/`end_sec` are stripped from `agent_visible/test_epochs.json`). Real public EEG waveforms are covered separately in `neuro_eeg_v2` (PhysioNet Sleep-EDF Expanded v1.0.0).
- **`docking_v1` runtime environment:** Core harness tests and stdlib demos require only Python 3.11+ standard library and `pytest`. `docking_v1` requires the local CPU venv (`.venv-docking` with `vina`, `openbabel-wheel`, `rdkit`, and `posebusters`); when using both `openbabel` and `rdkit`/`vina` in the same Python process, import `from openbabel import pybel` first.
- **`neuro_eeg_v2` statistical power & blinding:** `subject_id` is stripped from `data/neuro_eeg_v2/agent_visible/test_epochs.json` and kept only in `sealed/` for split-integrity gates. At `n = 160` test epochs (4 holdout subjects), the 3-channel reference margin over `Pz_Oz`-only (`0.8125` vs `0.7750` 1-NN and `0.7563` zscore 5-NN; `0.7938` vs `0.7563` after removing `log10_total_power`) is underpowered (`p > 0.34`).
- **`genomics_replay_v2` curation-lag snapshot:** `data/genomics_v2/agent_visible/hpo_snapshot_curation_lag.json` (91 genes) was captured on 25 Dec 2026 (`2026-12-25T12:09:09Z`) via the public JAX HPO API relying on curation lag (verified absent of all 10 Dec 2026 case-report PMIDs), not a pre-`2026-12-01` archive freeze.
- **What the offline v2 audit verified vs left unverified:**
  - *Verified offline:* 2x bit-exact demo replays for `neuro_eeg_v2` and `genomics_replay_v2`, all pre-run split/leakage negative controls (`agent_invocations = 0`) and scorer anti-gaming checks, full local suite (`78 passed`), and simulated fresh public clone (`49 passed, 29 skipped`), where `tests/test_v2_plugins_fresh_clone.py` exercises both v2 plugins on synthetic temporary fixtures (registration, blinding, offline runner, pre-run gates, and scorer anti-gaming checks) and does not reproduce the reported domain scores (the 29 real-fixture domain tests skip cleanly when gitignored `data/*/sealed/` is absent).
  - *Still unverified:* online re-fetch of the 6 new December 2026 Europe PMC full-text XMLs and raw PhysioNet Sleep-EDF EDF waveforms during the offline audit, absence of indirect (non-PMID) HPO annotation updates between `2026-12-01` and `2026-12-25`, and non-reference LLM or foundation-model agent runs (deterministic reference agents only).
- **Sealed artifacts:** Answer keys, unblinded provenance, and raw/candidate fixtures live under `data/*/sealed/` and `fixtures/` (excluded via `.gitignore`) and are enforced as sealed paths by the runner.

## Reproduction Commands

Run the unified v1 runner across all three domains and write `artifacts/v1_demo_summary.json`:

```bash
PYTHONPATH=src .venv-docking/bin/python examples/run_all_v1_demos.py
```

Run the full test suite (78 tests locally across core harness, v1 domains, v2 domains, and synthetic fresh-clone v2 plugin tests; on a fresh public clone without gitignored `data/*/sealed/`, `49 passed, 29 skipped`, exercising the core harness and both v2 plugins on synthetic temporary fixtures rather than reproducing reported domain scores):

```bash
PYTHONPATH=src .venv-docking/bin/pytest -q
```

Run individual domain demos:

```bash
PYTHONPATH=src .venv-docking/bin/python examples/run_docking_demo.py
PYTHONPATH=src .venv-docking/bin/python examples/run_genomics_demo.py
PYTHONPATH=src .venv-docking/bin/python examples/run_neuro_demo.py
PYTHONPATH=src .venv-docking/bin/python examples/run_neuro_v2_demo.py
PYTHONPATH=src .venv-docking/bin/python examples/run_genomics_v2_demo.py
PYTHONPATH=src python3 examples/run_demo.py
```
