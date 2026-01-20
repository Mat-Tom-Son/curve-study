# Curvature Without Trajectory

**Can Post-Hoc Fisher Information Predict Fine-Tuning Stability in Transformers?**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview

This repository contains the experimental infrastructure for investigating whether local curvature information, estimated post-hoc from model weights alone, can predict catastrophic failures during fine-tuning when optimizer state is unavailable.

### Research Questions

1. Can diagonal Fisher Information estimated post-hoc predict which learning rates will cause training instability after optimizer state reset?
2. Does the predictive validity of Fisher estimates vary by parameter group (QK vs. OV/MLP circuits)?
3. At what model depth does post-hoc curvature estimation become insufficient for predicting modification safety?

### Key Concepts

- **G×S Decomposition**: Separating transformer parameters into Geometry (QK, attention patterns) and Slack (OV/MLP, value transformations)
- **Fisher Information**: Diagonal approximation of local curvature used to predict safe learning rate bounds
- **Grokking Regime**: Training on modular addition where generalization emerges after extended memorization

## Quick Start

```bash
# Clone the repository
git clone https://github.com/[username]/curve-study.git
cd curve-study

# Install dependencies (all should already be available)
pip install -r requirements.txt

# Run tests to verify setup
pytest tests/ -v

# Quick smoke test (1 layer, 1 seed, 500 steps)
python scripts/01_train_models.py --depths 1 --seeds 0 --max_steps 500
```

## Full Experiment Reproduction

Run the complete experimental pipeline:

```bash
# 1. Train all models (15 total: 3 depths × 5 seeds)
python scripts/01_train_models.py

# 2. Compute Fisher estimates for each model
python scripts/02_compute_fisher.py

# 3. Run learning rate sweeps
python scripts/03_run_sweeps.py

# 4. Analyze results and generate figures
python scripts/04_analyze_results.py
```

Results will be saved to `./results/`:
- `checkpoints/` - Trained model weights
- `fisher/` - Fisher Information estimates
- `sweeps/` - Fine-tuning trajectory data
- `figures/` - Generated plots
- `analysis_summary.json` - Hypothesis test results

## Project Structure

```
curve-study/
├── config/
│   └── experiment.yaml       # YAML configuration
├── src/
│   ├── models.py             # Transformer architecture
│   ├── data.py               # Modular addition dataset
│   ├── training.py           # Training loop
│   ├── fisher.py             # Fisher estimation
│   ├── finetuning.py         # Learning rate sweeps
│   ├── analysis.py           # Statistical analysis
│   └── config.py             # Config loading
├── scripts/
│   ├── 01_train_models.py    # Train models
│   ├── 02_compute_fisher.py  # Compute Fisher
│   ├── 03_run_sweeps.py      # Run sweeps
│   └── 04_analyze_results.py # Analyze results
├── tests/                    # pytest test suite
├── docs/
│   └── osf-preregistration.md
└── experiment-harness.py     # Original monolithic harness
```

## Configuration

All experiment parameters are defined in `config/experiment.yaml`:

```yaml
model:
  n_layers: 1
  d_model: 128
  n_heads: 4

training:
  lr: 1.0e-3
  weight_decay: 1.0
  max_steps: 50000

experiment:
  depths: [1, 2, 4]
  seeds: [0, 1, 2, 3, 4]
```

## Hypotheses

| ID | Hypothesis | Test |
|----|------------|------|
| H1 | Curvature-stability correspondence: higher Fisher curvature → lower safe learning rate | Pearson r < -0.5 |
| H2 | G×S differentiation: QK curvature > OV/MLP curvature | Cohen's d > 0.8 |
| H3 | Depth-dependent validity: prediction accuracy decreases with depth | Interaction term in logistic regression |

## Citation

```bibtex
@misc{curve-study-2026,
  author = {Mat},
  title = {Curvature Without Trajectory: Post-Hoc Fisher Information for Fine-Tuning Safety},
  year = {2026},
  publisher = {GitHub},
  url = {https://github.com/[username]/curve-study}
}
```

## License

MIT License - see LICENSE file for details.
