"""
Configuration Loading Utilities
================================

YAML configuration loading and parsing.
Now includes trajectory, block Fisher, and instability configuration.
"""

import yaml
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional

from src.models import ModelConfig
from src.training import TrainingConfig
from src.trajectory import TrajectoryConfig
from src.fisher import FisherConfig
from src.finetuning import SweepConfig, InstabilityConfig
from src.fisher_block import BlockFisherConfig


@dataclass
class ExperimentConfig:
    """Full experiment configuration."""
    model: ModelConfig
    training: TrainingConfig
    fisher: FisherConfig
    sweep: SweepConfig
    # New Phase 1-2 configurations
    trajectory: TrajectoryConfig = field(default_factory=TrajectoryConfig)
    block_fisher: BlockFisherConfig = field(default_factory=BlockFisherConfig)
    instability: InstabilityConfig = field(default_factory=InstabilityConfig)
    # Experiment-level settings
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
            "trajectory": {
                "enabled": self.trajectory.enabled,
                "log_every": self.trajectory.log_every,
                "fisher_samples": self.trajectory.fisher_samples,
                "eigenvalue_iters": self.trajectory.eigenvalue_iters
            },
            "block_fisher": {
                "enabled": self.block_fisher.enabled,
                "eigenvalue_iters": self.block_fisher.eigenvalue_iters,
                "n_samples": self.block_fisher.n_samples
            },
            "instability": {
                "track_per_step_loss": self.instability.track_per_step_loss,
                "oscillation_window": self.instability.oscillation_window,
                "divergence_threshold": self.instability.divergence_threshold,
                "collapse_accuracy_threshold": self.instability.collapse_accuracy_threshold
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
    trajectory_cfg = cfg.get("trajectory", {})
    block_fisher_cfg = cfg.get("block_fisher", {})
    instability_cfg = cfg.get("instability", {})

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
        trajectory=TrajectoryConfig(
            enabled=trajectory_cfg.get("enabled", True),
            log_every=trajectory_cfg.get("log_every", 500),
            fisher_samples=trajectory_cfg.get("fisher_samples", 50),
            eigenvalue_iters=trajectory_cfg.get("eigenvalue_iters", 20)
        ),
        block_fisher=BlockFisherConfig(
            enabled=block_fisher_cfg.get("enabled", True),
            eigenvalue_iters=block_fisher_cfg.get("eigenvalue_iters", 20),
            n_samples=block_fisher_cfg.get("n_samples", 100)
        ),
        instability=InstabilityConfig(
            track_per_step_loss=instability_cfg.get("track_per_step_loss", True),
            oscillation_window=instability_cfg.get("oscillation_window", 0.2),
            divergence_threshold=instability_cfg.get("divergence_threshold", 10.0),
            collapse_accuracy_threshold=instability_cfg.get("collapse_accuracy_threshold", 0.60)
        ),
        depths=exp_cfg.get("depths", [1, 2, 4]),
        seeds=exp_cfg.get("seeds", [0, 1, 2, 3, 4]),
        output_dir=exp_cfg.get("output_dir", "./results"),
        device=exp_cfg.get("device", "cuda")
    )
