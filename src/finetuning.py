"""
Fine-Tuning Sweeps
==================

Learning rate sweep experiments with optimizer state reset
to test curvature-stability correspondence.

Now includes Edge-of-Stability (EoS) failure mode classification:
- Stable: Training remains well-behaved
- Oscillatory: Loss oscillates near 2/η boundary (EoS regime)
- Divergent: Loss explodes beyond recovery
"""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Literal
from pathlib import Path
import json
import numpy as np

from src.models import ModelConfig, ModularAdditionTransformer
from src.training import evaluate
from src.fisher import FisherEstimate


# Type alias for failure modes
FailureMode = Literal["stable", "oscillatory", "divergent"]


@dataclass
class InstabilityConfig:
    """Configuration for instability detection."""
    track_per_step_loss: bool = True
    oscillation_window: float = 0.2  # Last 20% for oscillation calculation
    divergence_threshold: float = 10.0  # 10x initial loss = divergence
    collapse_accuracy_threshold: float = 0.60  # Accuracy below this = collapse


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
    """Results from a single learning rate sweep with EoS metrics."""
    learning_rate: float
    accuracy_trajectory: List[Tuple[int, float]]  # (step, accuracy)
    final_accuracy: float
    collapsed: bool  # Did accuracy drop below threshold?
    collapse_step: Optional[int]  # Step where collapse occurred
    # New EoS metrics
    loss_trajectory: List[float]  # Full per-step loss trajectory
    oscillation_amplitude: float  # Std of last 20% of trajectory
    failure_mode: FailureMode  # "stable", "oscillatory", or "divergent"
    sharpness_at_failure: Optional[float]  # Top eigenvalue when failure detected

    def to_dict(self) -> dict:
        return {
            "learning_rate": self.learning_rate,
            "accuracy_trajectory": self.accuracy_trajectory,
            "final_accuracy": self.final_accuracy,
            "collapsed": self.collapsed,
            "collapse_step": self.collapse_step,
            "loss_trajectory": self.loss_trajectory,
            "oscillation_amplitude": self.oscillation_amplitude,
            "failure_mode": self.failure_mode,
            "sharpness_at_failure": self.sharpness_at_failure
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SweepResult":
        """Create from dictionary."""
        return cls(
            learning_rate=data["learning_rate"],
            accuracy_trajectory=[tuple(x) for x in data["accuracy_trajectory"]],
            final_accuracy=data["final_accuracy"],
            collapsed=data["collapsed"],
            collapse_step=data.get("collapse_step"),
            loss_trajectory=data.get("loss_trajectory", []),
            oscillation_amplitude=data.get("oscillation_amplitude", 0.0),
            failure_mode=data.get("failure_mode", "stable"),
            sharpness_at_failure=data.get("sharpness_at_failure")
        )


@dataclass
class FullSweepResults:
    """Results from complete learning rate sweep."""
    run_id: str
    baseline_accuracy: float
    sweep_results: List[SweepResult]
    max_safe_lr: Optional[float]  # Highest LR that didn't collapse
    fisher_predicted_lr: Dict[str, float]  # Per-group predictions
    # New aggregate metrics
    failure_mode_counts: Optional[Dict[str, int]] = None  # Count by failure mode
    critical_lr: Optional[float] = None  # Estimated transition LR

    def save(self, path: Path):
        """Save results to JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "run_id": self.run_id,
            "baseline_accuracy": self.baseline_accuracy,
            "sweep_results": [r.to_dict() for r in self.sweep_results],
            "max_safe_lr": self.max_safe_lr,
            "fisher_predicted_lr": self.fisher_predicted_lr,
            "failure_mode_counts": self.failure_mode_counts,
            "critical_lr": self.critical_lr
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path: Path) -> "FullSweepResults":
        """Load results from JSON."""
        with open(path) as f:
            data = json.load(f)
        data["sweep_results"] = [
            SweepResult.from_dict(r) for r in data["sweep_results"]
        ]
        return cls(**data)


def classify_instability(
    loss_trajectory: List[float],
    config: InstabilityConfig
) -> Tuple[FailureMode, float]:
    """
    Classify failure mode per Edge of Stability literature.
    
    Args:
        loss_trajectory: Full per-step loss trajectory
        config: Instability detection configuration
        
    Returns:
        Tuple of (failure_mode, oscillation_amplitude)
    """
    if len(loss_trajectory) < 2:
        return "stable", 0.0
    
    initial_loss = loss_trajectory[0]
    final_loss = loss_trajectory[-1]
    max_loss = max(loss_trajectory)
    
    # Oscillation = std of last X% of trajectory
    tail_start = int(len(loss_trajectory) * (1 - config.oscillation_window))
    tail = loss_trajectory[tail_start:]
    oscillation = float(np.std(tail)) if len(tail) > 1 else 0.0
    
    # Classification logic
    if max_loss > config.divergence_threshold * initial_loss:
        # Loss exploded - true divergence
        return "divergent", oscillation
    elif np.isnan(final_loss) or np.isinf(final_loss):
        # NaN/Inf - divergence
        return "divergent", oscillation
    elif oscillation > 0.5 * initial_loss:
        # High oscillation relative to initial loss - EoS regime
        return "oscillatory", oscillation
    else:
        # Stable training
        return "stable", oscillation


def find_critical_lr(sweep_results: List[SweepResult]) -> Optional[float]:
    """
    Find the critical learning rate where behavior transitions.
    
    This is the "knee" in the stability curve - the highest LR
    that remains stable before entering oscillatory/divergent regime.
    
    Args:
        sweep_results: List of sweep results sorted by LR
        
    Returns:
        Estimated critical LR, or None if not found
    """
    # Find highest stable LR and lowest unstable LR (for transition boundary)
    highest_stable_lr = None
    lowest_unstable_lr = None
    highest_unstable_lr = None  # Fallback when all unstable
    
    for r in sweep_results:
        if r.failure_mode == "stable":
            if highest_stable_lr is None or r.learning_rate > highest_stable_lr:
                highest_stable_lr = r.learning_rate
        else:
            if lowest_unstable_lr is None or r.learning_rate < lowest_unstable_lr:
                lowest_unstable_lr = r.learning_rate
            if highest_unstable_lr is None or r.learning_rate > highest_unstable_lr:
                highest_unstable_lr = r.learning_rate
    
    if highest_stable_lr is not None and lowest_unstable_lr is not None:
        # Geometric mean of boundary LRs
        return (highest_stable_lr * lowest_unstable_lr) ** 0.5
    elif highest_stable_lr is not None:
        return highest_stable_lr
    else:
        # All unstable: return highest tested LR
        return highest_unstable_lr


def run_finetune_sweep(
    model_state: dict,
    model_config: ModelConfig,
    sweep_config: SweepConfig,
    fisher_estimate: FisherEstimate,
    val_loader: DataLoader,
    train_loader: DataLoader,
    weight_decay: float = 1.0,
    seed: int = 42,
    device: str = "cuda",
    instability_config: Optional[InstabilityConfig] = None
) -> FullSweepResults:
    """
    Run learning rate sweep with optimizer state reset and EoS analysis.

    For each learning rate:
    1. Load model weights (no optimizer state)
    2. Create fresh Adam optimizer
    3. Fine-tune for n_steps
    4. Track accuracy and loss trajectory
    5. Classify failure mode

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
        instability_config: Optional instability detection config

    Returns:
        FullSweepResults containing all sweep data with EoS analysis
    """
    if instability_config is None:
        instability_config = InstabilityConfig()
    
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
        accuracy_trajectory: List[Tuple[int, float]] = [(0, baseline_acc)]
        loss_trajectory: List[float] = []
        collapsed = False
        collapse_step = None
        sharpness_at_failure = None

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
            
            # Track per-step loss
            loss_val = loss.item()
            if instability_config.track_per_step_loss:
                loss_trajectory.append(loss_val)

            # Check for NaN/Inf
            if torch.isnan(loss) or torch.isinf(loss):
                collapsed = True
                collapse_step = step
                break

            loss.backward()
            optimizer.step()

            # Evaluate periodically
            if step % sweep_config.eval_every == 0:
                acc = evaluate(model, val_loader, device)
                accuracy_trajectory.append((step, acc))

                if acc < instability_config.collapse_accuracy_threshold:
                    collapsed = True
                    collapse_step = step
                    break

        final_acc = accuracy_trajectory[-1][1] if accuracy_trajectory else 0.0
        
        # Classify failure mode
        failure_mode, oscillation = classify_instability(loss_trajectory, instability_config)
        
        # If collapsed but not yet classified as divergent, check failure mode
        if collapsed and failure_mode == "stable":
            # Collapsed means accuracy dropped - could be oscillatory or divergent
            if len(loss_trajectory) > 0 and max(loss_trajectory) > instability_config.divergence_threshold * loss_trajectory[0]:
                failure_mode = "divergent"
            else:
                failure_mode = "oscillatory"

        results.append(SweepResult(
            learning_rate=lr,
            accuracy_trajectory=accuracy_trajectory,
            final_accuracy=final_acc,
            collapsed=collapsed,
            collapse_step=collapse_step,
            loss_trajectory=loss_trajectory,
            oscillation_amplitude=oscillation,
            failure_mode=failure_mode,
            sharpness_at_failure=sharpness_at_failure
        ))

        print(f"  LR={lr:.0e}: final_acc={final_acc:.4f}, mode={failure_mode}, osc={oscillation:.4f}")

    # Sort results by learning rate (descending)
    results.sort(key=lambda r: r.learning_rate, reverse=True)

    # Find max safe LR
    max_safe_lr = None
    for r in results:
        if not r.collapsed:
            if max_safe_lr is None or r.learning_rate > max_safe_lr:
                max_safe_lr = r.learning_rate

    # Compute aggregate failure mode counts
    failure_mode_counts = {"stable": 0, "oscillatory": 0, "divergent": 0}
    for r in results:
        failure_mode_counts[r.failure_mode] += 1
    
    # Find critical LR
    critical_lr = find_critical_lr(results)

    return FullSweepResults(
        run_id="",  # Set by caller
        baseline_accuracy=baseline_acc,
        sweep_results=results,
        max_safe_lr=max_safe_lr,
        fisher_predicted_lr=fisher_estimate.predict_safe_lr(),
        failure_mode_counts=failure_mode_counts,
        critical_lr=critical_lr
    )
