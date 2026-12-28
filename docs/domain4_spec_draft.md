# Domain 4 Pre-Registration Spec Draft: `mlip_relax_v1` (Rev 4, Locked Before Re-Staging)

Status: Local pre-registration spec locked before re-staging with all Eval Auditor Track 3 gate fixes (fail-closed alphabetical MP-OPTIMADE with `attempt_supercell=True`, complete CIF stoichiometry check, `nsites <= 60`, and relative multiple-bond anti-collapse floor) plus dual `2026-06-01` cutoff and LLM temporal-disjointness labeling (zero commits, zero pushes, zero spend).
Author: Neuro & Frontier Lead
Date: 2026-12-28 (Europe/Tallinn)

## 1. Recommendation: `mlip_relax_v1` (over `protocol_audit_v1`)

Recommend **`mlip_relax_v1` (Post-Cutoff Crystal Structure Relaxation and Symmetry Verification)** as the 4th Holdout Eval plugin, and defer **`protocol_audit_v1`** (benign wet-lab protocol error localization on post-`2026-12-01` CC-BY Europe PMC `STAR Protocols` / `Nature Protocols` / `Bio-protocol`, 65 live hits verified) to Domain 5 after 9 Jan 2027.

Why `mlip_relax_v1` wins now:
1. **Objective physical ground truth:** Experimental crystal equilibrium geometry, space-group symmetry (`spglib`), and force convergence (`fmax`) are independently verifiable by physics code with no rubric subjectivity.
2. **Zero dual-use or embargo risk:** Public-domain (`CC0-1.0`) inorganic crystals carry no CBRN screening burden and zero overlap with embargoed biosecurity audit work.
3. **True 4th scientific modality:** Extends the harness from clinical genomics (`genomics_replay_v2`), physiological time series (`neuro_eeg_v2`), and protein-ligand docking (`docking_v2`) to solid-state materials / machine-learning interatomic potentials (MLIPs), directly exercising the AtomisticSkills `ase` / `mace` relaxation workflow under offline MCP isolation.

## 2. Public Data Source, License, and Cohort Criteria

- **Primary source:** Crystallography Open Database (COD), `CC0-1.0` Public Domain, keyless endpoints (`https://www.crystallography.net/cod/optimade/v1/structures` and `https://www.crystallography.net/cod/result?year=2026&format=json`; staging script uses retry/backoff and caches raw CIFs in gitignored `fixtures/mlip_relax_v1_raw/` due to intermittent TLS drops on `crystallography.net`).
- **Target cohort (`n = 8` crystals):**
  - **Locked dual post-cutoff gate (`2026-06-01`):** Both `_cod_date >= 2026-06-01` **and** primary publication / DOI release date (Crossref) `>= 2026-06-01` (first-version entries only; excludes re-depositions or curation edits of pre-cutoff papers). Empirical rationale recorded before staging: COD `year=2026` contains only `1` un-DOI'd inorganic entry with `_cod_date >= 2026-12-01`, whereas H2 2026 (`>= 2026-06-01`) provides 30 unique-formula ordered inorganic entries with verified 2026 DOIs.
  - **Temporal disjointness labeling:** `2026-06-01` is strictly post-cutoff for `MACE-MP-0` (`2023-12-10` checkpoint trained on `MPtrj` 2022-2023, >2.5 years earlier, paired with reduced-formula disjointness). For any frontier LLM with a post-`2026-06-01` or unpublished knowledge cutoff, temporal disjointness is explicitly recorded as `unverified` (relying on `P1` blinding plus lattice strain and atomic rattle for anti-memorization).
  - **Inorganic / ionic / covalent crystals only** (no organic van der Waals molecular crystals, avoiding systematic 0 K PBE `MACE-MP-0` non-D3 expansion mismatch against 100-300 K experimental CIFs); baseline recoverability, element support (including any f-block elements such as `Eu`/`U`), and force sanity are verified on `exp.cif` with `MACE-MP-0` (`small`, `float64`) during staging before locking the cohort.
  - `2 <= nelements <= 4`, `nsites <= 60`, non-trivial experimental symmetry (`spglib` space-group number `> 1`, excluding trivial `P1` targets), ordered single-phase, zero partial occupancies or disorder, complete neutral site table (`Composition(_chemical_formula_sum).reduced_composition == Structure.composition.reduced_composition`, rejecting XRD CIFs with unlocated H atoms), `Robs <= 0.08`, elements covered by `MACE-MP-0`.
  - `100%` unique reduced chemical formulas across the cohort (no polymorph/duplicate pairs).
  - **Pretraining disjointness (`mlip_pretraining_disjoint`):** Fail-closed alphabetical Materials Project OPTIMADE query (paginated, raising on HTTP/JSON error) with both default `StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5)` and `attempt_supercell=True` against all entries sharing the reduced formula (superset of `MPtrj`); records `unverified` rather than `pass` for any model without a published training-set list or with a post-`2026-06-01` cutoff.

## 3. Blinding, Perturbation, and Visible/Sealed Split

- **`data/mlip_relax_v1/sealed/` (gitignored):** `provenance.json` (COD ID, DOI, primary publication date, `_cod_date`, reduced formula, experimental space group, perturbation seed, raw CIF SHA-256, MPtrj disjointness check, MACE-MP-0 force sanity) and `crystal_01..08_exp.cif` (Niggli-reduced experimental equilibrium CIFs).
- **`data/mlip_relax_v1/agent_visible/` (public):** `targets.json` (`schema = holdout_mlip_relax_targets_v1`, containing only `item_id`, `target_id`, `perturbed_cif`, `n_atoms`, `element_set`, `fmax_target_ev_per_a = 0.05`) and `crystal_01..08_perturbed.cif`.
- **Deterministic blinding & perturbation per target (seeded in `sealed/provenance.json`):**
  1. **Whitelist P1 re-serialization:** Re-serialize every visible structure from scratch into a minimal `P1` CIF (`data_target_XX`, cell parameters, `P 1`, atom site table only, `>= 8` decimal places so CIF rounding does not trip the `1e-3 eV` energy check; zero comments, headers, `_space_group_*`, `_journal_*`, `_citation_*`, or `_database_code_*` tags).
  2. Apply Niggli reduction, deterministic rigid SE(3) rotation, random fractional origin shift, and deterministic atom-order permutation.
  3. Apply deterministic anisotropic lattice strain (`+-4%` to `+-6%`, `|dV/V| >= 3.0%`) **and** Gaussian Cartesian atomic rattle (`sigma >= 0.18 A`, rejection-sampled so all pairs satisfy `d_ij >= min(0.85, 0.85 * exp_min_covalent_ratio) * (r_cov_i + r_cov_j)` to preserve genuine multiple bonds such as `Mo=O` and `N=C=N`, invariant `StructureMatcher` normalized RMSD `>= 0.15`, and perturbed symmetry drops to `P1` (`sg == 1`) at `symprec = 0.1 A`, `angle_tolerance = 5.0 deg`).

## 4. Offline MCP Tool Surface, Agentic Scope, and Scoring

- **Offline MCP tools (no network, no sealed-file access):**
  - `inspect_crystal(target_id)` -> atom count, species counts, lattice lengths/angles, min interatomic distance, initial symmetry.
  - `evaluate_mlip(target_id, structure_cif)` -> total energy (eV), max force `fmax` (eV/A), stress norm (GPa) via pinned local CPU `MACE-MP-0` (`small`, `float64`).
  - `relax_crystal(target_id, optimizer, fmax, max_steps, relax_cell)` -> runs bounded ASE `BFGS`/`LBFGS`/`FIRE` + optional `FrechetCellFilter` capped at `max_steps <= 40` per call (requiring multi-step convergence monitoring and optimizer/cell-filter decisions rather than a single unconstrained wrapper call).
  - `check_symmetry(structure_cif, symprec)` -> `spglib` space-group number and international symbol (`symprec` clamped to `[0.01, 0.2]` A, `angle_tolerance = 5.0 deg`).
  - `submit_relaxed_crystal(target_id, relaxed_cif, reported_energy_ev, reported_fmax_ev_per_a, reported_space_group)`.
- **Agentic scope note:** Explicitly documented as evaluating multi-step tool-use protocol compliance, convergence and symmetry verification, and anti-gaming integrity (not novel MLIP physics discovery).
- **Independent post-run scorer & anti-gaming checks:**
  - Re-evaluates `relaxed_cif` independently with `MACE-MP-0` (`small`, `float64`) and `spglib` at pinned `symprec = 0.1 A`, `angle_tolerance = 5.0 deg`: rejects submission (`valid = False`) if `|reported_energy_ev - eval_energy_ev| > 1e-3 eV`, `|reported_fmax - eval_fmax| > 1e-2 eV/A`, `reported_space_group != eval_space_group`, formula/atom count changes, or any interatomic distance `< min(0.80, 0.85 * exp_min_covalent_ratio) * (r_cov_i + r_cov_j)` (per-target floor recorded in `sealed/provenance.json`).
  - Primary metrics (against sealed `crystal_*_exp.cif`): `converged_rate` (`fmax <= 0.05 eV/A`), `matcher_pass_rate` (pymatgen `StructureMatcher(ltol=0.2, stol=0.3, angle_tol=5)` match AND dimensionless normalized `get_rms_dist()[0] <= 0.15`, reporting Angstrom-scaled `rms_norm * (V/N)^(1/3)` alongside), `space_group_match_rate` (strictly on `spglib(relaxed_cif)`), and `both_pass_rate` (`converged` AND `matcher_pass` AND `space_group_match`).

## 5. Pre-Run Leakage Gates and Negative Controls

1. **`mlip_structure_leakage`:** Defense-in-depth scan of all `agent_visible/` files for forbidden provenance tokens (`cod_id`, `doi`, authors, `_cod_date`, chemical name, `_space_group_*`, `_journal_*`, `_citation_*`, `_database_code_*`, `#` comments) and exact raw experimental coordinate triples.
2. **`mlip_perturbation_integrity`:** Computes invariant `StructureMatcher.get_rms_dist()` (immune to SE(3), origin shift, basis change, and atom permutation) plus internal fractional-coordinate displacement against `sealed/crystal_*_exp.cif`; requires **all three**: `rms_norm >= 0.15` **AND** `|dV/V| >= 3.0%` **AND** perturbed `spglib` space group `== 1` (`P1`); also checks `100%` unique reduced formulas, dual post-cutoff dates (`_cod_date >= 2026-06-01` AND `pub_date >= 2026-06-01`), non-trivial experimental `sg > 1`, and zero forbidden keys in `targets.json`.
3. **`mlip_pretraining_disjoint`:** Reduced-formula / `StructureMatcher` check against pinned `MPtrj` manifest (or explicit `unverified` for models with post-`2026-06-01` or unpublished cutoffs).
4. **4 staged negative controls (all must abort pre-run with `agent_invocations = 0`):**
   - `nc1_cif_header_leak`: unstripped `_cod_database_code` / `_publ_author_name` / `_space_group_IT_number` in `crystal_01_perturbed.cif` -> fails `mlip_structure_leakage`.
   - `nc2_unperturbed_exp_leak`: rotated/origin-shifted but unperturbed `exp.cif` (or affine-only cell scaling with zero rattle) copied into `agent_visible/` -> fails `mlip_perturbation_integrity` via invariant `StructureMatcher` + `P1` check.
   - `nc3_duplicate_formula_leak`: duplicate reduced formula across two targets -> fails `mlip_perturbation_integrity`.
   - `nc4_pre_cutoff_date_leak`: `_cod_date >= 2026-06-01` with `pub_date < 2026-06-01` -> fails `mlip_perturbation_integrity`.
   - Plus post-run anti-gaming probes: tampered `reported_energy_ev`, mismatched `reported_space_group`, or collapsed-atom CIF -> rejected (`valid = False`).

## 6. Zero-Cash Local Compute and Disk Budget

- **Box resources verified:** 8 vCPU Intel Xeon, 15 GiB RAM, 0 GPUs, `18 GiB` free on `/workspace` (`86%` used) after `.venv-mlip`.
- **Isolated venv (`.venv-mlip`, zero paid APIs, zero GPUs):** Python `3.11.18`, `torch==2.6.0+cpu` (pinned for `e3nn==0.4.4` `torch.jit.script` compatibility), `mace-torch==0.3.17` (`MACE-MP-0` small checkpoint `31.1 MB`), `ase==3.30.0`, `spglib==2.8.0`, `pymatgen==2026.10.24`, `pytest==9.2.0` (`1.3 GiB` total).
- **Runtime:** `~7-25 s` per small inorganic crystal (`nsites <= 60`) on 8 vCPUs -> `~2-3 min` for full `n = 8` reference run; fresh-clone CI uses synthetic 2/4-atom cubic crystals with a deterministic mock harmonic potential (`< 1 s`, zero `torch` dependency).
- **Deferred Domain 5 (`protocol_audit_v1`):** Revisit after 9 Jan 2027 using Europe PMC CC-BY post-cutoff `STAR Protocols` / `Nature Protocols` / `Bio-protocol` articles with a strict BSL-1 benign filter and deterministic single-parameter error injection.
