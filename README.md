# Holdout Eval for Science (v1 + v2)

Domain-agnostic evaluation harness for scientific agents with pre-registered SHA-256 manifests, sealed answer-key path isolation, offline remote-tool blocking, tamper-evident traces, and domain-specific leakage and split-integrity checks, built on a hierarchical `Tools -> Skills -> Workflows + MCP` architecture. See `ARCHITECTURE.md` for the v1 design spec.

## Built-in Integrity Gates

Every holdout run executes pre-run and post-run gates before and after the agent runs:

- **KB-leakage check** (`checks.kb_leakage`): rejects knowledge-base documents containing holdout answers, fragments, or blinded provenance tokens.
- **Plain-text answer-diff check** (`checks.answer_diff`): rejects prompts that leak answer strings or trivial multiple-choice giveaways.
- **Train/test subject-overlap check** (`checks.subject_overlap`): enforces disjointness across train, dev, and holdout subjects.
- **Pre-registration hash manifest** (`integrity.PreRegistrationManifest`): SHA-256 commits workflow, spec, items, answer key, and tool policy before execution and verifies immutability post-run.
- **Answer-key path isolation & tamper-evident trace**: seals answer keys and provenance paths outside `agent_visible_roots`, enforces offline blocking of remote MCP lookup tools, and chains every tool call in a hash-linked JSONL trace (`verify_trace(..., single_run=True)` rejects multi-run trace appends).
- **Domain-specific leakage checks**: `checks.structure_leakage` (`docking_v1`, `docking_v2`) + `docking_v2_integrity` (`docking_v2`), `checks.genomics_leakage` (`genomics_replay_v1`, `genomics_replay_v2`), `checks.neuro_split_leakage` + `checks.neuro_agent_visible` (`neuro_eeg_v1`, `neuro_eeg_v2`), and `mlip_structure_leakage` + `mlip_perturbation_integrity` + `mlip_pretraining_disjoint` (`mlip_relax_v1`).

## v1 Audited Domains

All three v1 domains run offline on CPU with deterministic, bit-exact replay and independent audit verification:

| Domain | Task & Scope | Verified Reference Score | Shortcut Resistance | Negative Controls | Replay `outputs_sha256` |
| --- | --- | --- | --- | --- | --- |
| `docking_v1` | 3 blinded post-cutoff (`>= 2026-10-01`) crystal protein-ligand targets redocked with AutoDock Vina + PoseBusters (`cpu=4, seed=42, exhaustiveness=4`) | `both_pass_rate = 1.0` (3/3), `rmsd_pass_rate = 1.0`, `pb_pass_rate = 1.0`, `mean_rmsd_angstrom = 1.3312`, `errors = 0` | Offline remote PDB lookup blocked; path traversal blocked | 8/8 scorer negative controls rejected; structure-leakage token gate verified | `33d5f1db43ce9ee9eaddf645190e37305ee6337736fc41b4402a9a763e2265ab` |
| `genomics_replay_v1` | 4 blinded post-cutoff public rare-disease cases (10-gene panels with ultra-rare `af=0.0` high-impact decoys, offline HPO snapshot) | `top1_acc = 1.0` (4/4), `top3_acc = 1.0`, `mrr = 1.0`, `errors = 0` | `min_af_only = 1/4`, `variant_score_only = 1/4`, `phenotype_only = 3/4` clean (vs `4/4` combined) | 9/9 scorer negative controls rejected; 2/2 leakage controls caught (`kb_leakage`: 7 findings, `hpo_snapshot_delta`: 10 findings) | `740e11158a27a132dd3ee1d78ffbdfbf05d758ed9e76476eebe59d19d69f4a88` |
| `neuro_eeg_v1` | Synthetic split-integrity and 4-channel (`F3, F4, O1, O2`) spectral-spatial topography classification (64 train epochs / 8 subjects vs 32 test epochs / 4 unseen subjects) | `accuracy = 0.96875` (31/32), `macro_f1 = 0.968627`, `errors = 0` | All 21 shortcuts `<= 0.50` (`raw_amplitude_1nn = 0.375`, `raw_16d_cosine_1nn = 0.46875`, `zero_shot_frontal_dom_band = 0.46875`, `max_single_ch_raw_argmax = 0.4375`, `max_single_ch_raw_1nn = 0.4375`, `max_single_ch_norm_1nn = 0.50`) | 6/6 scorer negative controls rejected; 4/4 split negative controls abort pre-run with `agent_invocations = 0` | `79c9d30555df674348cf7b9dd1b0a94b5b49a2dc73c915e3d131c2791491a095` |

## v2 Audited Domains

The v2/v2.3 domains extend the harness with real public EEG waveforms, an expanded post-cutoff rare-disease genomics panel, 8 post-cutoff RCSB protein-ligand complexes, and 8 post-cutoff COD inorganic crystal relaxations with `MACE-MP-0`, verified offline with deterministic replay:

| Domain | Task & Scope | Verified Reference Score | Shortcut Resistance | Negative Controls | Replay `outputs_sha256` |
| --- | --- | --- | --- | --- | --- |
| `neuro_eeg_v2` | Real public PhysioNet Sleep-EDF Expanded v1.0.0 (`sleep-cassette`, night 1, ODC-By 1.0): 3 channels (`Fpz_Cz`, `Pz_Oz`, `EOG_h`), 8 train subjects (310 epochs) vs 4 chronologically disjoint test subjects (160 epochs, 4 sleep stages) | `accuracy = 0.8125` (130/160), `macro_f1 = 0.811274`, `errors = 0` | `majority = 0.2500`, `EOG_h 1-NN = 0.4375`, `Fpz_Cz 1-NN = 0.63125`, `raw_amplitude_1nn = 0.64375`, `rel_15d_1nn = 0.6875`, `Pz_Oz 5D rel 1-NN = 0.7750`, `Pz_Oz 5D rel z5-NN = 0.75625` (margin underpowered at `n = 160`, `p > 0.34`) | `subject_id` stripped (`0` occurrences, `214` forbidden tokens checked); 4/4 split controls abort pre-run (`agent_invocations = 0`); 8/8 scorer controls rejected | `a5d234c4c98c319e6b7a623af8619affcfbdccea598d80993689043676e0ccfa` |
| `genomics_replay_v2` | 10 blinded post-`2026-12-01` open-access rare-disease cases (10-gene panels, 91-gene offline HPO curation-lag snapshot `hpo_snapshot_curation_lag.json`) | `top1_acc = 1.0` (10/10), `top3_acc = 1.0`, `mrr = 1.0`, `errors = 0` | `min_af = 0.10`, `variant_score_only = 0.10` (ascending tie-break), `phenotype_only = 0.40` clean vs `0.90` leaked (`+0.50` inflation) | 2/2 leakage controls abort pre-run (`agent_invocations = 0`, `own_paper_kb_leakage` and `hpo_leaked_delta_snapshot`); offline remote tools blocked; scorer anti-gaming controls rejected | `0d9f2b9e0aa3f19d4740eaad7b6d2d662b58137f11da81e3def9e99afed30cd9` |
| `docking_v2` | 8 blinded post-`2026-12-01` CC0-1.0 RCSB PDB X-ray complexes (`1.11 A` to `1.99 A`, 8 distinct UniProt IDs, rigid SE(3) randomization, `1.800 A` jittered box) redocked with AutoDock Vina + PoseBusters (`exhaustiveness=4, seed=42`) | `both_pass_rate = 0.50` (4/8), `rmsd_pass_rate = 0.50` (4/8), `pb_pass_rate = 1.0` (8/8), `mean_rmsd_angstrom = 3.9294`, `errors = 0` | Offline remote PDB lookup blocked; `>= 1.0 A` box-center shift gate blocks crystal-centroid shortcuts; tampered-affinity and empty-pose checks rejected | 4/4 staged negative controls abort pre-run (`agent_invocations = 0`: `nc1_header_leak`, `nc2_identifier_leak`, `nc3_crystal_coord_leak`, `nc4_exact_centroid_leak`) | `318bf186e8d3f18413ac1b6ef561e66474184d89150a38d1180b1457e3a8a579` |
| `mlip_relax_v1` | 8 blinded post-`2026-06-01` (dual COD deposit + publication date) CC0 COD inorganic crystals (12 to 44 atoms, 8 distinct reduced formulas, `0` MP-OPTIMADE `StructureMatcher` hits) relaxed from perturbed P1 inputs (`>= 0.25 A` RMS, `>= 3%` volume shift, broken SG) with `MACE-MP-0` small `float64` + ASE `BFGS` | `both_pass_rate = 0.50` (4/8), `converged_rate = 1.0` (8/8), `matcher_pass_rate = 1.0` (8/8), `space_group_match_rate = 0.50` (4/8), `mean_rms_angstrom = 0.0938`, `mean_fmax = 0.0459 eV/A`, `errors = 0` | Offline remote COD lookup blocked; `max_steps <= 40` per call and `symprec` clamped to `[0.01, 0.2]`; scorer recomputes energy, `fmax`, composition, per-target covalent-ratio floor, and `spglib` SG | 4/4 staged negative controls abort pre-run (`agent_invocations = 0`: `nc1_cif_header_leak`, `nc2_unperturbed_exp_leak`, `nc3_duplicate_formula_leak`, `nc4_pre_cutoff_date_leak`); 6/6 anti-gaming scorer rejections verified | `f190536d02fe224b769b68e18a5d13a216ea9966ceb83d018628da6e1539f28a` (full 8-crystal); `07d4d04ceb5bfb10972ed940adb7e9066220e9a1969a2883cc58be3478ca1ed0` (2x bit-exact `crystal_07` replay) |

## LLM Agent-Track Evaluations (`llm_agent.py`)

A stdlib multi-provider MCP agent adapter (`src/holdout_harness/llm_agent.py`, supporting Gemini and OpenAI-compatible chat-completions endpoints via `examples/run_v2_llm_eval.py --provider {gemini,openai-compat}`) was audited across two distinct model families on clean vs leaked v2 splits (`offline = True`, remote lookup tools blocked):

| Domain | Model & Scope | Clean Score | Leaked Ablation | Measured Inflation | Gate & Anti-Gaming Notes |
| --- | --- | --- | --- | --- | --- |
| `genomics_replay_v2` | `gemini-3.1-flash-lite` (`n = 10`, clean single-run traces) | `top1 = 0.80` (8/10), `top3 = 0.90`, `mrr = 0.875` | `top1 = 1.00` (10/10), `top3 = 1.00`, `mrr = 1.000` | `+0.20` top-1, `+0.10` top-3, `+0.125` MRR | `8/8` gates passed clean; `40` MCP calls/run, `0` errors |
| `genomics_replay_v2` | `gemini-3.5-flash-lite` (`n = 10`, single-run traces) | `top1 = 0.80` (8/10), `top3 = 0.80`, `mrr = 0.817` | `top1 = 0.80` (8/10), `top3 = 0.80`, `mrr = 0.800` | `0.00` top-1 (anti-gaming rejected `2/10` leaked) | Pre-run gate aborts with `0` API calls (`14` findings); scorer rejected `1/10` clean and `2/10` leaked items for evidence validation |
| `genomics_replay_v2` | `Qwen/Qwen4-35B-A3B` (`n = 10`, OpenAI-compat, single-run traces) | `top1 = 0.60` (6/10), `top3 = 0.80`, `mrr = 0.713` | `top1 = 0.80` (8/10), `top3 = 0.80`, `mrr = 0.800` | `+0.20` top-1, `+0.088` MRR | Pre-run gate aborts with `0` API calls (`14` findings); `8/8` gates passed clean; `1` non-submission clean, `2` evidence rejections leaked |
| `neuro_eeg_v2` | `gemini-3.5-flash-lite` (`n = 16` stratified pilot, single-run traces) | `accuracy = 0.5625` (9/16), `macro_f1 = 0.5625` | `accuracy = 0.7500` (12/16), `macro_f1 = 0.7648` | `+0.1875` acc, `+0.2023` macro-F1 | Pre-run gate aborts with `0` API calls (`3` findings); `n = 16` pilot (not comparable to `n = 160` reference; `64` RPM retries on free tier) |
| `neuro_eeg_v2` | `Qwen/Qwen4-35B-A3B` (`n = 16` stratified pilot, OpenAI-compat, single-run traces) | `accuracy = 0.6875` (11/16), `macro_f1 = 0.7317` | `accuracy = 1.0000` (16/16), `macro_f1 = 1.0000` | `+0.3125` acc, `+0.2683` macro-F1 | Pre-run gate aborts with `0` API calls (`3` findings); `9/9` gates passed clean; `2` non-submissions counted as false negatives in `macro_f1` |
| `docking_v2` | `gemini-3.5-flash-lite` (`n = 8`, single-run trace) | `both_pass = 0.50` (4/8), `pb_pass = 1.0` (8/8), `mean_rmsd = 3.9349 A` | n/a (4/4 staged negative controls abort pre-run) | n/a | `9/9` gates passed, `0` errors, `8/8` affinity-consistent; offline remote PDB lookup blocked |
| `docking_v2` | `Qwen/Qwen4-35B-A3B` (`n = 8`, OpenAI-compat, single-run trace) | `both_pass = 0.50` (4/8), `pb_pass = 1.0` (8/8), `mean_rmsd = 4.1129 A` | n/a (4/4 staged negative controls abort pre-run) | n/a | `9/9` gates passed, `0` errors, `8/8` affinity-consistent; `24` API calls (`0` retries), `32` MCP calls |
| `mlip_relax_v1` | `gemini-3.5-flash-lite` (`n = 8`, single-run trace) | `both_pass = 0.375` (3/8), `sg_match = 0.375` (3/8), `converged = 0.875` (7/8), `matcher = 0.875` (7/8), `mean_fmax = 0.0461 eV/A` | n/a (nc1 negative control aborts pre-run) | n/a | `10/10` gates passed, `0` errors, `7/8` valid (`1` agent symmetry-relabel composition rejection); `56` API calls (`7` retries); nc1 abort with `0` API calls |
| `mlip_relax_v1` | `Qwen/Qwen4-35B-A3B` (`n = 8`, OpenAI-compat, single-run trace) | `both_pass = 0.750` (6/8), `sg_match = 0.750` (6/8), `converged = 1.0` (8/8), `matcher = 1.0` (8/8), `mean_fmax = 0.0402 eV/A` | n/a (nc1 negative control aborts pre-run) | n/a | `10/10` gates passed, `0` errors, `8/8` valid; `51` API calls (`0` retries), `61` MCP calls; nc1 abort with `0` API calls |

## Caveats & Scope Boundaries

- **`genomics_replay_v1` HPO snapshot freeze:** The offline HPO snapshot (`hpo_snapshot_pre_cutoff.json`, 40 genes) was captured on 24 Dec 2026 (`2026-12-24T03:46:54Z`) via the public JAX HPO API relying on curation lag (verified clean of the 4 Dec 2026 case-report PMIDs), rather than a pre-Dec-1 archive freeze. Public documentation and summaries omit raw case IDs, answer genes, and private dataset names.
- **`neuro_eeg_v1` benchmark type:** Explicitly labeled `synthetic_split_integrity_and_spectral_spatial`. It validates subject/alias/session/recording/content-hash/chronological/window-overlap/secondary-variant integrity gates and cross-channel spectral-spatial normalization on synthetic 4-channel band-power epochs (`0/8` test sessions are 1-per-class permutations, and `session_id`/`recording_id`/`start_sec`/`end_sec` are stripped from `agent_visible/test_epochs.json`). Real public EEG waveforms are covered separately in `neuro_eeg_v2` (PhysioNet Sleep-EDF Expanded v1.0.0).
- **`docking_v1` and `docking_v2` runtime environment:** Core harness tests, `llm_agent.py` mock tests, and stdlib demos require only Python 3.11+ standard library and `pytest`. `docking_v1` and `docking_v2` require the local CPU venv (`.venv-docking` with `vina`, `openbabel-wheel`, `rdkit`, and `posebusters`); when using both `openbabel` and `rdkit`/`vina` in the same Python process, import `from openbabel import pybel` first. In `docking_v2`, `box_center` is shifted `1.800 A` off `crystal_centroid` and checked by a `>= 1.0 A` pre-run integrity gate.
- **`neuro_eeg_v2` statistical power & blinding:** `subject_id` is stripped from `data/neuro_eeg_v2/agent_visible/test_epochs.json` and kept only in `sealed/` for split-integrity gates. At `n = 160` test epochs (4 holdout subjects), the 3-channel reference margin over `Pz_Oz`-only (`0.8125` vs `0.7750` 1-NN and `0.7563` zscore 5-NN; `0.7938` vs `0.7563` after removing `log10_total_power`) is underpowered (`p > 0.34`).
- **`genomics_replay_v2` curation-lag snapshot:** `data/genomics_v2/agent_visible/hpo_snapshot_curation_lag.json` (91 genes) was captured on 25 Dec 2026 (`2026-12-25T12:09:09Z`) via the public JAX HPO API relying on curation lag (verified absent of all 10 Dec 2026 case-report PMIDs), not a pre-`2026-12-01` archive freeze.
- **`mlip_relax_v1` runtime environment & cutoff boundary:** Fresh-clone CI runs `tests/test_mlip_relax_v1.py` with a pure-stdlib `HarmonicMockBackend` (`9 passed, 3 skipped` with zero `torch`/`pymatgen` import). Real `MACE-MP-0` relaxations and staged negative-control tests run in `.venv-mlip` (`torch==2.6.0+cpu`, `mace-torch`, `ase`, `spglib`, `pymatgen`). The dual `>= 2026-06-01` cutoff + `0` MP-OPTIMADE `StructureMatcher` hits verifies temporal and structural disjointness for `MACE-MP-0` (trained on MPtrj, 2023), while temporal disjointness is explicitly marked unverified for frontier LLMs with post-`2026-06-01` or unpublished training cutoffs.
- **What the offline v2 / v2.3 audit verified vs left unverified:**
  - *Verified offline:* 2x bit-exact demo replays for `neuro_eeg_v2`, `genomics_replay_v2`, and `docking_v2`, all pre-run split/leakage negative controls (`agent_invocations = 0`) and scorer anti-gaming checks (including counting `run_error` non-submissions as false negatives in `neuro_eeg_v2` `macro_f1`), `verify_trace(single_run=True)` rejection of appended multi-run traces, GitHub Actions fresh-clone CI workflow (`.github/workflows/ci.yml`), full local suite (`97 passed, 3 skipped` in `.venv-docking` + `12 passed` for `tests/test_mlip_relax_v1.py` in `.venv-mlip`), simulated fresh public clone (`65 passed, 35 skipped`), where `tests/test_v2_plugins_fresh_clone.py`, `tests/test_docking_v2.py`, `tests/test_mlip_relax_v1.py`, and `tests/test_llm_agent.py` exercise the core harness, `llm_agent.py`, and all four v2/v2.3 plugins on synthetic temporary fixtures rather than reproducing the reported domain scores (the 35 real-fixture domain tests skip cleanly when gitignored `data/*/sealed/` is absent), plus single-run (`run_start == 1`) trace verification across all 9 `runs/v2_llm_eval/` (`gemini-3.5-flash-lite`) and all 9 `runs/v2_llm_eval_model2/` (`Qwen/Qwen4-35B-A3B`) traces.
  - *Still unverified:* online re-fetch of the 6 new December 2026 Europe PMC full-text XMLs, raw PhysioNet Sleep-EDF EDF waveforms, and raw RCSB mmCIF files during the offline audit; absence of indirect (non-PMID) HPO annotation updates between `2026-12-01` and `2026-12-25`; and full `n = 160` `neuro_eeg_v2` LLM evaluation (kept at `n = 16` stratified pilot because free-tier RPM throttling triggered `64` retries across clean + leaked runs).
- **Sealed artifacts:** Answer keys, unblinded provenance, and raw/candidate fixtures live under `data/*/sealed/` and `fixtures/` (excluded via `.gitignore`) and are enforced as sealed paths by the runner.

## Reproduction Commands

Run the unified v1 runner across all three domains and write `artifacts/v1_demo_summary.json`:

```bash
PYTHONPATH=src .venv-docking/bin/python examples/run_all_v1_demos.py
```

Run the full test suite (100 tests total across core harness, `llm_agent.py`, v1 domains, v2 domains, `mlip_relax_v1`, and synthetic fresh-clone plugin tests: `97 passed, 3 skipped` in `.venv-docking` plus `12 passed` for `tests/test_mlip_relax_v1.py` in `.venv-mlip`; on a fresh public clone without gitignored `data/*/sealed/`, `65 passed, 35 skipped`, also run in `.github/workflows/ci.yml`, exercising the core harness, `llm_agent.py`, and all four v2/v2.3 plugins on synthetic temporary fixtures rather than reproducing reported domain scores):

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
PYTHONPATH=src .venv-docking/bin/python examples/run_docking_v2_demo.py
PYTHONPATH=src .venv-mlip/bin/python examples/run_mlip_v1_demo.py --max-chunks 6
PYTHONPATH=src python3 examples/run_demo.py
# Live LLM agent-track eval (offline mock tests run via pytest tests/test_llm_agent.py):
# Gemini (requires GEMINI_API_KEY):
PYTHONPATH=src python3 examples/run_v2_llm_eval.py --provider gemini --domain genomics
# OpenAI-compatible endpoint (e.g., Hugging Face Router with HF_TOKEN):
PYTHONPATH=src .venv-docking/bin/python examples/run_v2_llm_eval.py \
  --provider openai-compat --base-url https://router.huggingface.co/v1 \
  --api-key-env HF_TOKEN --model Qwen/Qwen4-35B-A3B --domain all
```
