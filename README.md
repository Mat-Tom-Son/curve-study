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
- **Edge-of-Stability**: Failure mode classification (stable/oscillatory/divergent) during fine-tuning

## Quick Start

```bash
# Clone the repository
git clone https://github.com/[username]/curve-study.git
cd curve-study

# Install dependencies (if needed)
pip install -r requirements.txt

# Run tests to verify setup
pytest tests/ -v

# Quick smoke test (~2 minutes)
python run_all.py --quick
```

## Running the Full Experiment

The complete pipeline is managed by `run_all.py`:

```bash
# Full experiment (6-12 hours, recommended overnight)
python run_all.py

# Medium test run (~1-2 hours)
python run_all.py --depths 1 2 --max_steps 30000

# Custom configuration
python run_all.py --depths 1 --seeds 0 1 2    # Specific conditions
python run_all.py --device cpu                 # Force CPU
```

### Pipeline Stages

| Stage | Script | Description | Est. Time |
|-------|--------|-------------|-----------|
| 1 | Training | Train 15 models (3 depths × 5 seeds) with trajectory logging | 4-8 hours |
| 2 | Fisher | Compute diagonal + block Fisher estimates | 30 min |
| 3 | Sweeps | Run 405 LR sweeps with EoS failure classification | 2-4 hours |
| 4 | Analysis | Generate figures and hypothesis test results | < 1 min |

### Features

- 📊 **Real-time progress bars** for each stage
- 💡 **Insight boxes** with intermediate analysis
- ⏱️ **Timing summaries** per stage
- ✓/✗ **Hypothesis verdicts** at completion
- 🔄 **Auto-resume** - skips already-completed runs
- 📈 **Trajectory logging** - curvature dynamics during training
- 🔬 **Block Fisher validation** - eigenvalue-based curvature analysis

### Individual Scripts

You can also run stages independently:

```bash
python scripts/01_train_models.py      # Train models
python scripts/02_compute_fisher.py    # Compute Fisher estimates
python scripts/03_run_sweeps.py        # Run LR sweeps
python scripts/04_analyze_results.py   # Generate analysis
```

## Results

After running, results are saved to `./results/`:

```
results/
├── checkpoints/          # Trained model weights
├── trajectories/         # Curvature trajectory logs (NEW)
├── fisher/               # Diagonal Fisher estimates
├── block_fisher/         # Block-diagonal Fisher estimates (NEW)
├── sweeps/               # Fine-tuning trajectory data + failure modes
├── figures/              # Generated plots
│   ├── h2_curvature_comparison.png
│   ├── h3_depth_validity.png
│   ├── failure_mode_distribution.png
│   └── collapse_by_lr.png
└── analysis_summary.json # Hypothesis test results
```

## Project Structure

```
curve-study/
├── config/
│   └── experiment.yaml       # YAML configuration (includes trajectory/block settings)
├── src/
│   ├── models.py             # Transformer + G×S decomposition + per-layer/head groups
│   ├── data.py               # Modular addition dataset
│   ├── training.py           # Training loop with trajectory integration
│   ├── trajectory.py         # Curvature trajectory logging (NEW)
│   ├── fisher.py             # Diagonal Fisher estimation
│   ├── fisher_block.py       # Block-diagonal Fisher with power iteration (NEW)
│   ├── finetuning.py         # LR sweeps + EoS failure classification
│   ├── analysis.py           # Statistical analysis
│   └── config.py             # Config loading (trajectory/block/instability)
├── scripts/                  # Individual stage scripts
├── tests/                    # pytest test suite (80+ tests)
├── docs/
│   ├── osf-preregistration.md
│   └── ENHANCEMENT_SCOPE.md  # Literature-informed enhancement roadmap
└── run_all.py                # Complete pipeline runner
```

## Configuration

All experiment parameters are defined in `config/experiment.yaml`:

```yaml
model:
  n_layers: 1          # Overridden per-experiment
  d_model: 128
  n_heads: 4
  d_mlp: 512
  p: 113               # Modulus for addition task

training:
  lr: 1.0e-3
  weight_decay: 1.0
  max_steps: 50000
  convergence_threshold: 0.99

# Curvature trajectory logging during training
trajectory:
  enabled: true
  log_every: 500       # Steps between curvature samples
  fisher_samples: 50   # Samples for fast Fisher
  eigenvalue_iters: 20 # Power iteration for sharpness

# Block-diagonal Fisher validation
block_fisher:
  enabled: true
  eigenvalue_iters: 20
  n_samples: 100

# Edge-of-Stability failure detection
instability:
  track_per_step_loss: true
  oscillation_window: 0.2    # Last 20% for oscillation calculation
  divergence_threshold: 10.0 # 10× initial loss = divergence
  collapse_accuracy_threshold: 0.60

experiment:
  depths: [1, 2, 4]
  seeds: [0, 1, 2, 3, 4]
  device: cuda
```

## Hypotheses

| ID | Hypothesis | Operationalization | Threshold |
|----|------------|-------------------|-----------|
| H1 | Curvature-stability correspondence | Pearson r between log(Fisher) and log(safe LR) | r < -0.5 |
| H2 | G×S differentiation | QK curvature > OV/MLP curvature | Ratio > 1.0 |
| H3 | Depth-dependent validity | Prediction accuracy decreases with model depth | Monotonic decrease |

## New in This Version

### Trajectory Logging
- **Fast Fisher sampling** - efficient curvature estimation during training
- **Sharpness tracking** - top Hessian eigenvalue via power iteration
- **Weight norm monitoring** - per-group weight norm evolution

### Block-Diagonal Fisher
- **Layer-wise block Fisher** - validates diagonal approximation claims
- **Streaming eigenvalue estimation** - memory-efficient power iteration
- **Condition number analysis** - block structure insights

### Edge-of-Stability Classification
- **Per-step loss tracking** - full loss trajectory during sweeps
- **Failure mode classification** - stable, oscillatory, or divergent
- **Critical LR detection** - automatic transition point estimation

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
