"""
Fine-Tuning Sweeps
==================

Learning rate sweep experiments with optimizer state reset
to test curvature-stability correspondence.
"""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import json

from src.models import ModelConfig, ModularAdditionTransformer
from src.training import evaluate
from src.fisher import FisherEstimate


@dataclass
class SweepConfig:
    """Fine-tuning sweep parameters."""
    learning_rates: List[float] = field(default_factory=lambda: [
        1e-1, 5e-2, 1e-2, 5e-3, 1e-3, 5e-4, 1e-4, 5e-5, 1e-5
    ])
    n_steps: int = 100
    eval_every: int = 10


@dataclass
class SweepResult:
    """Results from a single learning rate sweep."""
    learning_rate: float
    accuracy_trajectory: List[Tuple[int, float]]  # (step, accuracy)
    final_accuracy: float
    collapsed: bool  # Did accuracy drop below 60%?
    collapse_step: Optional[int]  # Step where collapse occurred

    def to_dict(self) -> dict:
        return {
            "learning_rate": self.learning_rate,
            "accuracy_trajectory": self.accuracy_trajectory,
            "final_accuracy": self.final_accuracy,
            "collapsed": self.collapsed,
            "collapse_step": self.collapse_step
        }


@dataclass
class FullSweepResults:
    """Results from complete learning rate sweep."""
    run_id: str
    baseline_accuracy: float
    sweep_results: List[SweepResult]
    max_safe_lr: Optional[float]  # Highest LR that didn't collapse
    fisher_predicted_lr: Dict[str, float]  # Per-group predictions

    def save(self, path: Path):
        """Save results to JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "run_id": self.run_id,
            "baseline_accuracy": self.baseline_accuracy,
            "sweep_results": [r.to_dict() for r in self.sweep_results],
            "max_safe_lr": self.max_safe_lr,
            "fisher_predicted_lr": self.fisher_predicted_lr
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path: Path) -> "FullSweepResults":
        """Load results from JSON."""
        with open(path) as f:
            data = json.load(f)
        data["sweep_results"] = [
            SweepResult(**{
                **r,
                "accuracy_trajectory": [tuple(x) for x in r["accuracy_trajectory"]]
            })
            for r in data["sweep_results"]
        ]
        return cls(**data)


def run_finetune_sweep(
    model_state: dict,
    model_config: ModelConfig,
    sweep_config: SweepConfig,
    fisher_estimate: FisherEstimate,
    val_loader: DataLoader,
    train_loader: DataLoader,
    weight_decay: float = 1.0,
    seed: int = 42,
    device: str = "cuda"
) -> FullSweepResults:
    """
    Run learning rate sweep with optimizer state reset.

    For each learning rate:
    1. Load model weights (no optimizer state)
    2. Create fresh Adam optimizer
    3. Fine-tune for n_steps
    4. Track accuracy trajectory

    Args:
        model_state: Pre-trained model state dict
        model_config: Model configuration
        sweep_config: Sweep parameters
        fisher_estimate: Fisher estimate for predictions
        val_loader: Validation data
        train_loader: Training data
        weight_decay: Weight decay for optimizer
        seed: Random seed
        device: Device to run on

    Returns:
        FullSweepResults containing all sweep data
    """
    results = []

    # Baseline accuracy
    model = ModularAdditionTransformer(model_config).to(device)
    model.load_state_dict(model_state)
    baseline_acc = evaluate(model, val_loader, device)

    # Randomize learning rate order
    lrs = sweep_config.learning_rates.copy()
    torch.manual_seed(seed)
    perm = torch.randperm(len(lrs)).tolist()
    lrs = [lrs[i] for i in perm]

    for lr in lrs:
        # Fresh model and optimizer
        model = ModularAdditionTransformer(model_config).to(device)
        model.load_state_dict(model_state)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay
        )

        # Fine-tune
        trajectory: List[Tuple[int, float]] = [(0, baseline_acc)]
        collapsed = False
        collapse_step = None

        model.train()
        train_iter = iter(train_loader)

        for step in range(1, sweep_config.n_steps + 1):
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                x, y = next(train_iter)

            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            logits = model(x)
            loss = F.cross_entropy(logits, y)

            # Check for NaN
            if torch.isnan(loss):
                collapsed = True
                collapse_step = step
                break

            loss.backward()
            optimizer.step()

            # Evaluate periodically
            if step % sweep_config.eval_every == 0:
                acc = evaluate(model, val_loader, device)
                trajectory.append((step, acc))

                if acc < 0.60:
                    collapsed = True
                    collapse_step = step
                    break

        final_acc = trajectory[-1][1] if trajectory else 0.0

        results.append(SweepResult(
            learning_rate=lr,
            accuracy_trajectory=trajectory,
            final_accuracy=final_acc,
            collapsed=collapsed,
            collapse_step=collapse_step
        ))

        print(f"  LR={lr:.0e}: final_acc={final_acc:.4f}, collapsed={collapsed}")

    # Sort results by learning rate (descending)
    results.sort(key=lambda r: r.learning_rate, reverse=True)

    # Find max safe LR
    max_safe_lr = None
    for r in results:
        if not r.collapsed:
            if max_safe_lr is None or r.learning_rate > max_safe_lr:
                max_safe_lr = r.learning_rate

    return FullSweepResults(
        run_id="",  # Set by caller
        baseline_accuracy=baseline_acc,
        sweep_results=results,
        max_safe_lr=max_safe_lr,
        fisher_predicted_lr=fisher_estimate.predict_safe_lr()
    )
