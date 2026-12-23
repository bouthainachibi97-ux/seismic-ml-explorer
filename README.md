# Seismic Anomaly Explorer (ML + SHAP)

An interactive Python and Streamlit prototype for automated seismic attribute extraction, unsupervised anomaly detection (`Isolation Forest`), and post-hoc feature attribution (`SHAP`) on `SEG-Y` datasets. Built as a technical portfolio piece aligned with **Uppsala University PhD position UFV-PA 2026/4147** (*Machine Learning for Geophysical Data Integration and Mineral Exploration*).

## Overview

Deep mineral exploration workflows often deal with unlabelled, high-volume reflection data where anomalous zones (such as faults, lithological contrasts, or mineralized lenses) must be flagged before detailed interpretation. This prototype combines signal-level physics features with explainable machine learning:

1. **Physical Attribute Extraction (`src/features.py`)**: Reads `SEG-Y` traces via `segyio` and computes sliding-window descriptors—instantaneous envelope (Hilbert transform), local RMS energy, variance, absolute amplitude, and zero-crossing rate.
2. **Unsupervised Anomaly Detection & Explainability (`src/model.py`)**: Standardizes extracted features, fits an `Isolation Forest` model to score candidate anomalies without requiring prior labels, and computes `TreeExplainer` SHAP values to quantify which physical attributes drive each detection.
3. **Synthetic Benchmark Generator (`src/generate_synthetic_segy.py`)**: Generates a reproducible 2D `SEG-Y` survey (`data/synthetic_survey.sgy`) with horizontal reflectors, a Ricker wavelet, additive noise, and a localized anomaly for offline testing.
4. **Interactive App (`app.py`)**: Provides a Streamlit interface to toggle between synthetic surveys and uploaded `.sgy`/`.segy` files, tune window size and contamination ratios, inspect side-by-side seismic sections and SHAP rankings, and export detected points to CSV.

