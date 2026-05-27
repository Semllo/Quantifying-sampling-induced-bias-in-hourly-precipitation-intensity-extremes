# Controlled coarsening audit of hourly precipitation products

This repository contains the Python code used for the manuscript:

**Decomposing temporal-support, phase-alignment, and rainfall-regime effects in hourly precipitation extremes: a controlled-coarsening audit of sub-hourly station products**

The study audits how hourly precipitation diagnostics change when near-regular sub-hourly station records are reconstructed at coarser reporting cadences. The workflow separates temporal-support loss, phase alignment, aggregation method, rainfall concentration regime, and residual uncertainty after a simple cadence-aware correction.

## Main analyses

- Controlled coarsening from 5-min observations to 15-, 30-, and 60-min reporting across phase offsets.
- Comparison of naive timestamp binning (M0) and overlap-aware aggregation (M1).
- Cadence-versus-phase decomposition: zero-offset result, offset-median result, and phase-sensitivity envelope.
- Rainfall-concentration stratification into concentrated, mixed, and distributed wet hours.
- Comparison with the classical 1.13 fixed-window to moving-window 60-min accumulation adjustment.
- Leave-one-station-out cadence- and regime-aware correction experiment.
- Operational M0-versus-M1 exceedance-flag comparison.
- Sensitivity excluding the 29--31 October 2024 DANA window.
- External replication using DWD 1-min precipitation data.

## Data availability

The AVAMET observations used in the main case study are not redistributed here. They were obtained from AVAMET and may be requested from AVAMET subject to their terms and conditions.

To run the AVAMET workflow, place the input file in the repository root as:

```text
avamet_all.parquet
```

The DWD replication uses openly available DWD Climate Data Center 1-minute precipitation observations:

https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/1_minute/precipitation/

## Environment

Python 3.11+ is recommended.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install --upgrade pip
.venv/Scripts/python -m pip install -r requirements.txt
```

On Linux/macOS, replace `.venv/Scripts/python` with `.venv/bin/python`.

## Core reproduction

```bash
.venv/Scripts/python run_experiment.py
```

To skip figure generation:

```bash
.venv/Scripts/python run_experiment.py --skip-figures
```

## Scripts

- `01_select_truth_subset_v1.py`: select the high-frequency AVAMET station subset.
- `03_build_overlap_reference.py`: build overlap-aware hourly reference products.
- `07_protocol_frozen_experiment.py`: run the controlled coarsening experiment.
- `08_make_protocol_frozen_figures.py`: generate core manuscript figures.
- `10_mitigation_moving_window.py`: moving-window mitigation analysis.
- `11_hydrologic_bridge_ams60.py`: AMS60 product-sensitivity bridge.
- `12_dwd_external_generalization.py`: DWD external replication.
- `13_make_dwd_external_figures.py`: DWD replication figures.
- `14_dwd_external_hydrologic_bridge_ams60.py`: DWD AMS60 bridge.
- `15_reviewer_hardening_experiments.py`: reviewer-response analyses including regime sensitivity, DANA exclusion, phase prevalence, and M0/M1 flag changes.
- `16_make_m0_m1_schematic.py`: M0/M1 schematic figure.
- `run_experiment.py`: runner for the core workflow.

## Key outputs

The scripts write derived outputs to `results/` and figures to `figures/`. Key manuscript outputs include:

- `results/protocol_frozen_quantiles_summary.csv`
- `results/protocol_frozen_topk_summary.csv`
- `results/protocol_frozen_exceedance_summary.csv`
- `results/reviewer_exp2_cadence_phase_decomposition_summary.csv`
- `results/reviewer_exp1_regime_quantiles_summary.csv`
- `results/reviewer_exp3_tp40_comparison_summary.csv`
- `results/reviewer_exp5_cadence_correction_summary.csv`
- `results/reviewer_m0_m1_exceedance_flag_changes_summary.csv`
- `results/reviewer_dana2024_exclusion_p99_m1_summary.csv`
- `results/dwd_external_summary_p99_bias.csv`
- `results/dwd_external_summary_undercount.csv`

