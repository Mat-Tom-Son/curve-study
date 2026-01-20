"""
Configuration Loading Utilities
================================

YAML configuration loading and parsing.
"""

import yaml
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional

from src.models import ModelConfig
from src.training import TrainingConfig
from src.fisher import FisherConfig
from src.finetuning import SweepConfig


@dataclass
class ExperimentConfig:
    """Full experiment configuration."""
    model: ModelConfig
    training: TrainingConfig
    fisher: FisherConfig
    sweep: SweepConfig
    depths: List[int] = field(default_factory=lambda: [1, 2, 4])
    seeds: List[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    output_dir: str = "./results"
    device: str = "cuda"

    def get_run_id(self, depth: int, seed: int) -> str:
        """Generate unique run identifier."""
        return f"depth{depth}_seed{seed}"

    def to_dict(self) -> dict:
        """Serialize for logging."""
        return {
            "model": self.model.__dict__,
            "training": self.training.__dict__,
            "fisher": {"calibration_sizes": self.fisher.calibration_sizes},
            "sweep": {
                "learning_rates": self.sweep.learning_rates,
                "n_steps": self.sweep.n_steps
            },
            "depths": self.depths,
            "seeds": self.seeds,
            "output_dir": self.output_dir,
            "device": self.device
        }


def load_config(config_path: Path) -> ExperimentConfig:
    """
    Load experiment configuration from YAML file.

    Args:
        config_path: Path to YAML config file

    Returns:
        ExperimentConfig with all settings
    """
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    model_cfg = cfg.get("model", {})
    training_cfg = cfg.get("training", {})
    fisher_cfg = cfg.get("fisher", {})
    sweep_cfg = cfg.get("sweep", {})
    exp_cfg = cfg.get("experiment", {})

    return ExperimentConfig(
        model=ModelConfig(
            n_layers=model_cfg.get("n_layers", 1),
            d_model=model_cfg.get("d_model", 128),
            n_heads=model_cfg.get("n_heads", 4),
            d_mlp=model_cfg.get("d_mlp", 512),
            p=model_cfg.get("p", 113),
            dropout=model_cfg.get("dropout", 0.0)
        ),
        training=TrainingConfig(
            lr=training_cfg.get("lr", 1e-3),
            weight_decay=training_cfg.get("weight_decay", 1.0),
            batch_size=training_cfg.get("batch_size", 512),
            max_steps=training_cfg.get("max_steps", 50000),
            convergence_threshold=training_cfg.get("convergence_threshold", 0.99),
            convergence_patience=training_cfg.get("convergence_patience", 1000),
            checkpoint_every=training_cfg.get("checkpoint_every", 500)
        ),
        fisher=FisherConfig(
            calibration_sizes=fisher_cfg.get("calibration_sizes", [100, 500, 1000]),
            batch_size=fisher_cfg.get("batch_size", 64)
        ),
        sweep=SweepConfig(
            learning_rates=sweep_cfg.get("learning_rates", [
                1e-1, 5e-2, 1e-2, 5e-3, 1e-3, 5e-4, 1e-4, 5e-5, 1e-5
            ]),
            n_steps=sweep_cfg.get("n_steps", 100),
            eval_every=sweep_cfg.get("eval_every", 10)
        ),
        depths=exp_cfg.get("depths", [1, 2, 4]),
        seeds=exp_cfg.get("seeds", [0, 1, 2, 3, 4]),
        output_dir=exp_cfg.get("output_dir", "./results"),
        device=exp_cfg.get("device", "cuda")
    )
