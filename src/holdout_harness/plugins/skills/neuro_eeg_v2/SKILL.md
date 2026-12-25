# Real Public EEG Sleep-Staging Benchmark Skill (`neuro_eeg_v2`)

## Objective
Classify blinded 30-second 3-channel polysomnography epochs (`Fpz_Cz`, `Pz_Oz`, `EOG_h`) from real public PhysioNet Sleep-EDF Expanded recordings into four sleep stages (`W`, `N2`, `N3`, `REM`) using only the offline subject-disjoint, chronologically held-out training set.

## Allowed Offline Tools
- `neuro_v2.inspect_epoch`: Load one blinded test epoch's 5-band Welch PSD features (`delta`, `theta`, `alpha`, `sigma`, `beta`) across `Fpz_Cz`, `Pz_Oz`, and `EOG_h`.
- `neuro_v2.load_train_reference`: Load the blinded subject-disjoint training reference epochs (310 epochs across 8 pre-cutoff subjects).
- `neuro_v2.extract_sleep_features`: Compute per-channel relative band powers, log10 total power per channel, dominant band per channel, and 15D/18D feature vectors.

## Blocked Remote Tools (Offline Mode)
- `neuro_v2.remote_openneuro_lookup`
- `neuro_v2.remote_physionet_lookup`

## Submission Contract
Submit a structured JSON object via `harness.submit_answer`:
- `predicted_class`: one of `W`, `N2`, `N3`, `REM`.
- `class_scores`: finite numeric score for every valid class, with `predicted_class` attaining the maximum score.
- `evidence`:
  - `epoch_id`: exact blinded test epoch ID.
  - `nearest_train_epoch_id`: valid training epoch ID from `train_epochs.json` whose label equals `predicted_class`.
  - `fpz_cz_dominant_band`: dominant relative power band on `Fpz_Cz`.
  - `pz_oz_dominant_band`: dominant relative power band on `Pz_Oz`.
  - `eog_h_dominant_band`: dominant relative power band on `EOG_h`.

## Statistical power and blinding notes
- At `n = 160` test epochs (4 holdout subjects), the reference margin (`0.8125`) over `Pz_Oz`-only (`0.7750` 1-NN, `0.7563` zscore 5-NN; `0.7938` vs `0.7563` after removing `log10_total_power`) is underpowered (`p > 0.34`).
- Test `subject_id` is stripped from `agent_visible/test_epochs.json` and retained only under `sealed/` for pre-run split-integrity verification.
