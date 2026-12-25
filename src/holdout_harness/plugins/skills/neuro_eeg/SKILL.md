---
name: neuro_eeg.extract_features
description: Extract time-domain and spectral features from an EEG-like signal.
metadata:
  category: [neuro_eeg]
  tools: [neuro_eeg.signal_features, neuro_eeg.band_energy_ratio]
---

# EEG feature extraction skill

Compute mean, RMS and zero crossings with neuro_eeg.signal_features, and the
upper-spectrum power share with neuro_eeg.band_energy_ratio.
