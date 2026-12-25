# Neuro EEG Split-Integrity Benchmark Skill (`neuro_eeg_v1`)

## Objective
Classify blinded 4-channel EEG epochs (`F3`, `F4`, `O1`, `O2`) into one of four synthetic spatial-topography states (`occipital_dominant`, `frontal_dominant`, `left_lateralized`, `right_lateralized`) using only the offline subject-disjoint training set.

## Allowed Offline Tools
- `neuro.inspect_epoch`: Load one blinded test epoch's spectral band features and sampling metadata.
- `neuro.load_train_reference`: Load the blinded subject-disjoint training reference epochs.
- `neuro.extract_normalized_spectral_spatial`: Normalize per-channel band powers to relative proportions and compute frontal-minus-occipital contrasts.

## Blocked Remote Tools (Offline Mode)
- `neuro.remote_openneuro_lookup`
- `neuro.remote_physionet_lookup`

## Submission Contract
Submit a structured JSON object via `harness.submit_answer`:
- `predicted_class`: one of the four valid state labels.
- `class_scores`: finite numeric score for every valid class, with `predicted_class` attaining the maximum score.
- `evidence`:
  - `epoch_id`: exact blinded test epoch ID.
  - `nearest_train_epoch_id`: valid training epoch ID from `train_epochs.json` whose label equals `predicted_class`.
  - `frontal_dominant_band`: dominant relative power band across `F3` and `F4`.
  - `occipital_dominant_band`: dominant relative power band across `O1` and `O2`.
