# Reproducibility Pack - Paper 1

Minimal Python-only package to reproduce the frozen protocol experiment.

## Included scripts (only required ones)

- `paper 1/repro/01_select_truth_subset_v1.py`
- `paper 1/repro/03_build_overlap_reference.py`
- `paper 1/repro/07_protocol_frozen_experiment.py`
- `paper 1/repro/08_make_protocol_frozen_figures.py`
- `paper 1/repro/run_experiment.py` (runner)

## Requirements

- Python 3.11+ recommended
- Input dataset in repository root: `avamet_all.parquet`
- Python packages: see `paper 1/repro/requirements.txt`

## Reproduce experiment (from repository root)

```bash
python -m venv .venv
.venv/Scripts/python -m pip install --upgrade pip
.venv/Scripts/python -m pip install -r "paper 1/repro/requirements.txt"
.venv/Scripts/python "paper 1/repro/run_experiment.py"
```

If you want to skip figures:

```bash
.venv/Scripts/python "paper 1/repro/run_experiment.py" --skip-figures
```

## Main outputs

- `paper 1/results/protocol_frozen_quantiles_summary.csv`
- `paper 1/results/protocol_frozen_topk_summary.csv`
- `paper 1/results/protocol_frozen_exceedance_summary.csv`
- `paper 1/results/protocol_frozen_diagnostics.json`
- `paper 1/figures/figure1_tail_bias_vs_delta_method.png`
- `paper 1/figures/figure2_topk_overlap_loss.png`
- `paper 1/figures/figure3_exceedance_distortion.png`
- `paper 1/figures/figure4_controls_mass_vs_peak_and_wind.png`

## Block for GitHub README

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r "paper 1/repro/requirements.txt"
.venv/Scripts/python "paper 1/repro/run_experiment.py"
```
