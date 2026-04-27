# A spatio-temporal statistical framework for heatwave attribution under climate change

This repository contains the full computational workflow used in the paper:

**A spatio-temporal statistical framework for heatwave attribution under climate change**

---

## Overview

This project implements an end-to-end statistical pipeline for heatwave/extreme temperature attribution using MRI-ESM2 CMIP6 data.

The workflow includes:

1. Preprocessing daily temperature data
2. Construction of temperature anomalies (JJA)
3. Empirical threshold estimation (e.g. 95th percentile)
4. Extremal dependence clustering (FasterPAM)
5. GMST (global mean surface temperature) covariate construction
6. Preparation of inputs for:
   - Bayesian Spatial Quantile Regression (BSQR, in R)
   - Bayesian Spatial GEV (PyMC)
7. Bayesian spatial GEV modeling
8. Neural Bayes estimator training
9. Bootstrap-based uncertainty quantification
10. Return-level estimation and causal attribution analysis

---

## Repository structure

```text
.
├── config.py                  # Central configuration (paths, constants)
├── scripts/                  # All processing scripts
├── models/                   # Statistical and neural network models
├── cache/                    # (ignored) intermediate data
├── results/                  # (ignored) outputs and figures
└── README.md