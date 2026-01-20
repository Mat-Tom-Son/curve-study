"""
Fisher Information Estimation
=============================

Diagonal Fisher Information estimation for predicting fine-tuning safety.
Fisher_ii = E[(∂L/∂θ_i)²]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from pathlib import Path
from datetime import datetime

from src.models import ModularAdditionTransformer


@dataclass
class FisherConfig:
    """Fisher estimation parameters."""
    calibration_sizes: List[int] = field(default_factory=lambda: [100, 500, 1000])
    batch_size: int = 64


@dataclass
class FisherEstimate:
    """Container for Fisher Information estimates."""
    diagonal: Dict[str, torch.Tensor]  # Per-parameter-group diagonal Fisher
    calibration_size: int
    model_config: dict
    timestamp: str

    def save(self, path: Path):
        """Save Fisher estimate to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "diagonal": {k: v.cpu() for k, v in self.diagonal.items()},
            "calibration_size": self.calibration_size,
            "model_config": self.model_config,
            "timestamp": self.timestamp
        }, path)

    @classmethod
    def load(cls, path: Path) -> "FisherEstimate":
        """Load Fisher estimate from disk."""
        data = torch.load(path, weights_only=False)
        return cls(**data)

    def get_curvature_summary(self) -> Dict[str, Dict[str, float]]:
        """Compute summary statistics for each parameter group."""
        summary = {}
        for group_name, fisher_diag in self.diagonal.items():
            summary[group_name] = {
                "mean": fisher_diag.mean().item(),
                "std": fisher_diag.std().item(),
                "max": fisher_diag.max().item(),
                "min": fisher_diag.min().item(),
                "median": fisher_diag.median().item()
            }
        return summary

    def predict_safe_lr(self, group_name: Optional[str] = None) -> Dict[str, float]:
        """
        Predict safe learning rate based on stability bound: η < 2/λ_max.

        Args:
            group_name: Optional specific group to predict for

        Returns:
            Dictionary mapping group names to predicted safe learning rates
        """
        predictions = {}
        groups = [group_name] if group_name else self.diagonal.keys()

        for name in groups:
            if name in self.diagonal:
                max_curvature = self.diagonal[name].max().item()
                # Add small epsilon to avoid division by zero
                predictions[name] = 2.0 / (max_curvature + 1e-8)

        return predictions


def estimate_fisher(
    model: ModularAdditionTransformer,
    dataloader: DataLoader,
    n_samples: int,
    device: str = "cuda"
) -> FisherEstimate:
    """
    Estimate diagonal Fisher Information.

    Fisher_ii = E[(∂L/∂θ_i)²]

    Computed by accumulating squared gradients over calibration samples.

    Args:
        model: The model to estimate Fisher for
        dataloader: Dataloader providing calibration samples
        n_samples: Number of samples to use for estimation
        device: Device to run on

    Returns:
        FisherEstimate containing diagonal Fisher values per parameter group
    """
    model.eval()

    # Initialize accumulators for each parameter
    fisher_accum = {
        name: torch.zeros_like(param)
        for name, param in model.named_parameters()
    }

    n_accumulated = 0

    for x, y in dataloader:
        if n_accumulated >= n_samples:
            break

        x, y = x.to(device), y.to(device)
        batch_size = x.size(0)

        # Process each sample individually for proper Fisher estimation
        for i in range(min(batch_size, n_samples - n_accumulated)):
            model.zero_grad()
            logits = model(x[i:i+1])
            loss = F.cross_entropy(logits, y[i:i+1])
            loss.backward()

            # Accumulate squared gradients
            for name, param in model.named_parameters():
                if param.grad is not None:
                    fisher_accum[name] += param.grad.detach() ** 2

            n_accumulated += 1

    # Average
    for name in fisher_accum:
        fisher_accum[name] /= n_accumulated

    # Group by G×S decomposition
    param_groups = model.get_parameter_groups()
    grouped_fisher: Dict[str, torch.Tensor] = {}

    for group_name, params in param_groups.items():
        # Concatenate Fisher diagonals for all params in group
        group_fishers = []
        for param in params:
            # Find matching accumulated fisher
            for name, p in model.named_parameters():
                if p is param:
                    group_fishers.append(fisher_accum[name].flatten())
                    break

        if group_fishers:
            grouped_fisher[group_name] = torch.cat(group_fishers)

    return FisherEstimate(
        diagonal=grouped_fisher,
        calibration_size=n_accumulated,
        model_config=model.config.__dict__,
        timestamp=datetime.now().isoformat()
    )
