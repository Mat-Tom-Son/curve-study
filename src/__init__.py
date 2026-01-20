"""
Curve Study: Post-Hoc Curvature Estimation for Modification Safety
===================================================================

This package provides the experimental infrastructure for testing whether
diagonal Fisher Information can predict fine-tuning stability in transformers.
"""

from src.models import ModelConfig, TransformerBlock, ModularAdditionTransformer
from src.data import ModularAdditionDataset, get_dataloaders
from src.training import TrainingConfig, TrainingState, train_model, evaluate
from src.fisher import FisherConfig, FisherEstimate, estimate_fisher
from src.finetuning import SweepConfig, SweepResult, FullSweepResults, run_finetune_sweep
from src.analysis import compute_prediction_accuracy, compute_gs_curvature_ratio
from src.config import ExperimentConfig, load_config

__version__ = "0.1.0"
__all__ = [
    # Models
    "ModelConfig",
    "TransformerBlock",
    "ModularAdditionTransformer",
    # Data
    "ModularAdditionDataset",
    "get_dataloaders",
    # Training
    "TrainingConfig",
    "TrainingState",
    "train_model",
    "evaluate",
    # Fisher
    "FisherConfig",
    "FisherEstimate",
    "estimate_fisher",
    # Finetuning
    "SweepConfig",
    "SweepResult",
    "FullSweepResults",
    "run_finetune_sweep",
    # Analysis
    "compute_prediction_accuracy",
    "compute_gs_curvature_ratio",
    # Config
    "ExperimentConfig",
    "load_config",
]
