"""
Training Loop
=============

Training infrastructure with checkpointing and convergence detection
for the grokking regime. Now includes trajectory logging for curvature
dynamics during training.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
from pathlib import Path

from src.models import ModelConfig, ModularAdditionTransformer
from src.data import get_dataloaders
from src.trajectory import (
    TrajectoryConfig, TrajectoryMetrics, TrajectoryLog,
    sample_trajectory_metrics
)


@dataclass
class TrainingConfig:
    """Training hyperparameters."""
    lr: float = 1e-3
    weight_decay: float = 1.0
    batch_size: int = 512
    max_steps: int = 50000
    convergence_threshold: float = 0.99
    convergence_patience: int = 1000  # Steps to sustain threshold
    checkpoint_every: int = 500
    seed: int = 42


@dataclass
class TrainingState:
    """Checkpoint state for training."""
    step: int
    model_state: dict
    optimizer_state: dict
    best_val_acc: float
    convergence_steps: int  # Steps at convergence threshold
    train_losses: List[float]
    val_accs: List[Tuple[int, float]]
    config: dict
    trajectory_metrics: Optional[List[dict]] = None  # Trajectory snapshots

    def save(self, path: Path):
        """Save checkpoint to disk."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "step": self.step,
            "model_state": self.model_state,
            "optimizer_state": self.optimizer_state,
            "best_val_acc": self.best_val_acc,
            "convergence_steps": self.convergence_steps,
            "train_losses": self.train_losses,
            "val_accs": self.val_accs,
            "config": self.config,
            "trajectory_metrics": self.trajectory_metrics
        }, path)

    @classmethod
    def load(cls, path: Path) -> "TrainingState":
        """Load checkpoint from disk."""
        data = torch.load(path, weights_only=False)
        # Handle loading older checkpoints without trajectory_metrics
        if "trajectory_metrics" not in data:
            data["trajectory_metrics"] = None
        return cls(**data)


def evaluate(model: nn.Module, loader: DataLoader, device: str) -> float:
    """Compute accuracy on a dataset."""
    model.eval()
    correct, total = 0, 0

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            preds = logits.argmax(dim=-1)
            correct += (preds == y).sum().item()
            total += y.size(0)

    model.train()
    return correct / total


def train_model(
    model_config: ModelConfig,
    training_config: TrainingConfig,
    output_dir: Path,
    run_id: str,
    device: str = "cuda",
    trajectory_config: Optional[TrajectoryConfig] = None
) -> Tuple[ModularAdditionTransformer, TrainingState]:
    """
    Train a model to convergence with checkpointing and optional trajectory logging.

    Args:
        model_config: Model architecture configuration
        training_config: Training hyperparameters
        output_dir: Directory to save checkpoints
        run_id: Unique identifier for this run
        device: Device to train on
        trajectory_config: Optional trajectory logging configuration

    Returns:
        Trained model and final training state
    """
    # Setup
    torch.manual_seed(training_config.seed)
    model = ModularAdditionTransformer(model_config).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config.lr,
        weight_decay=training_config.weight_decay
    )

    train_loader, val_loader = get_dataloaders(
        p=model_config.p,
        batch_size=training_config.batch_size,
        seed=training_config.seed
    )

    # Training state
    train_losses: List[float] = []
    val_accs: List[Tuple[int, float]] = []
    convergence_steps = 0
    best_val_acc = 0.0

    # Trajectory logging
    trajectory_log: Optional[TrajectoryLog] = None
    if trajectory_config is not None and trajectory_config.enabled:
        trajectory_log = TrajectoryLog(
            run_id=run_id,
            config={
                "trajectory": {
                    "log_every": trajectory_config.log_every,
                    "fisher_samples": trajectory_config.fisher_samples,
                    "eigenvalue_iters": trajectory_config.eigenvalue_iters
                },
                "model": model_config.__dict__,
                "training": training_config.__dict__
            }
        )

    checkpoint_dir = Path(output_dir) / "checkpoints" / run_id
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Training loop
    model.train()
    train_iter = iter(train_loader)
    current_val_acc = 0.0  # Track for trajectory logging

    for step in range(training_config.max_steps):
        # Get batch (cycle through data)
        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            x, y = next(train_iter)

        x, y = x.to(device), y.to(device)

        # Forward/backward
        optimizer.zero_grad()
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        optimizer.step()

        train_losses.append(loss.item())

        # Evaluate
        if step % 100 == 0:
            current_val_acc = evaluate(model, val_loader, device)
            val_accs.append((step, current_val_acc))

            if current_val_acc > best_val_acc:
                best_val_acc = current_val_acc

            # Check convergence
            if current_val_acc >= training_config.convergence_threshold:
                convergence_steps += 100
            else:
                convergence_steps = 0

            print(
                f"[{run_id}] Step {step}: loss={loss.item():.4f}, "
                f"val_acc={current_val_acc:.4f}, convergence_steps={convergence_steps}"
            )

            # Checkpoint
            if step % training_config.checkpoint_every == 0 and step > 0:
                state = TrainingState(
                    step=step,
                    model_state=model.state_dict(),
                    optimizer_state=optimizer.state_dict(),
                    best_val_acc=best_val_acc,
                    convergence_steps=convergence_steps,
                    train_losses=train_losses,
                    val_accs=val_accs,
                    config={
                        "model": model_config.__dict__,
                        "training": training_config.__dict__
                    },
                    trajectory_metrics=[m.to_dict() for m in trajectory_log.metrics] if trajectory_log else None
                )
                state.save(checkpoint_dir / f"step_{step:06d}.pt")

            # Stop if converged
            if convergence_steps >= training_config.convergence_patience:
                print(f"[{run_id}] Converged at step {step}")
                break

        # Trajectory logging (separate from eval frequency)
        if trajectory_log is not None and step % trajectory_config.log_every == 0:
            print(f"[{run_id}] Sampling trajectory metrics at step {step}...")
            metrics = sample_trajectory_metrics(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                step=step,
                train_loss=loss.item(),
                val_acc=current_val_acc,
                config=trajectory_config,
                device=device
            )
            trajectory_log.append(metrics)

    # Save trajectory log if enabled
    if trajectory_log is not None:
        trajectory_dir = Path(output_dir) / "trajectories"
        trajectory_dir.mkdir(parents=True, exist_ok=True)
        trajectory_log.save(trajectory_dir / f"{run_id}_trajectory.json")

    # Save final checkpoint
    final_state = TrainingState(
        step=step,
        model_state=model.state_dict(),
        optimizer_state=optimizer.state_dict(),
        best_val_acc=best_val_acc,
        convergence_steps=convergence_steps,
        train_losses=train_losses,
        val_accs=val_accs,
        config={
            "model": model_config.__dict__,
            "training": training_config.__dict__
        },
        trajectory_metrics=[m.to_dict() for m in trajectory_log.metrics] if trajectory_log else None
    )
    final_state.save(checkpoint_dir / "final.pt")

    return model, final_state

