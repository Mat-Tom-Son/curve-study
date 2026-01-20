# Curve Study Project Setup

## Tasks

- [x] Create implementation plan for project scaffolding
- [x] Set up directory structure per pre-registration spec
- [x] Create YAML configuration system
- [x] Split experiment harness into modular components
  - [x] `src/models.py` - Transformer architecture
  - [x] `src/data.py` - Modular addition dataset
  - [x] `src/training.py` - Training loop with checkpointing
  - [x] `src/fisher.py` - Fisher Information estimation
  - [x] `src/finetuning.py` - Learning rate sweep experiments
  - [x] `src/analysis.py` - Statistical analysis
  - [x] `src/config.py` - YAML config loading
- [x] Create executable scripts
  - [x] `scripts/01_train_models.py`
  - [x] `scripts/02_compute_fisher.py`
  - [x] `scripts/03_run_sweeps.py`
  - [x] `scripts/04_analyze_results.py`
- [x] Set up project infrastructure
  - [x] `README.md`
  - [x] `requirements.txt`
  - [x] `.gitignore`
  - [x] `pyproject.toml`
- [x] Create test suite skeleton
- [x] Verify project runs correctly
