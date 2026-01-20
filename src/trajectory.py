"""
Training Trajectory Logging
===========================

Curvature trajectory logging during training to capture the dynamics
of the grokking transition. Includes fast Fisher sampling and power
iteration for top Hessian eigenvalue estimation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import json
from pathlib import Path


@dataclass
class TrajectoryConfig:
    """Configuration for trajectory logging."""
    enabled: bool = True
    log_every: int = 500          # Steps between trajectory samples
    fisher_samples: int = 50      # Samples for fast Fisher estimate
    eigenvalue_iters: int = 20    # Power iteration steps
    eigenvalue_tol: float = 1e-6  # Early stopping tolerance


@dataclass
class TrajectoryMetrics:
    """Snapshot of curvature metrics at a training step."""
    step: int
    train_loss: float
    val_acc: float
    # Fisher means by parameter group
    fisher_qk_mean: float
    fisher_ov_mean: float
    fisher_mlp_mean: float
    fisher_embed_mean: float
    # Weight norms by parameter group
    weight_norm_qk: float
    weight_norm_ov: float
    weight_norm_mlp: float
    weight_norm_embed: float
    # Hessian top eigenvalue (sharpness)
    top_eigenvalue: float
    # Timestamp
    timestamp: str = ""

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now().isoformat()

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "TrajectoryMetrics":
        """Create from dictionary."""
        return cls(**data)


@dataclass
class TrajectoryLog:
    """Complete trajectory log for a training run."""
    run_id: str
    metrics: List[TrajectoryMetrics] = field(default_factory=list)
    config: Optional[dict] = None

    def append(self, metrics: TrajectoryMetrics):
        """Add a metrics snapshot."""
        self.metrics.append(metrics)

    def save(self, path: Path):
        """Save trajectory to JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "run_id": self.run_id,
            "config": self.config,
            "metrics": [m.to_dict() for m in self.metrics]
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path: Path) -> "TrajectoryLog":
        """Load trajectory from JSON."""
        with open(path) as f:
            data = json.load(f)
        return cls(
            run_id=data["run_id"],
            config=data.get("config"),
            metrics=[TrajectoryMetrics.from_dict(m) for m in data["metrics"]]
        )


def compute_weight_norms(model: nn.Module) -> Dict[str, float]:
    """
    Compute L2 norms of weights by parameter group.
    
    Args:
        model: Model with get_parameter_groups() method
        
    Returns:
        Dictionary mapping group names to L2 norms
    """
    groups = model.get_parameter_groups()
    norms = {}
    
    for group_name, params in groups.items():
        total_sq_norm = sum(p.norm().item() ** 2 for p in params)
        norms[group_name] = total_sq_norm ** 0.5
    
    return norms


def estimate_fisher_fast(
    model: nn.Module,
    dataloader: DataLoader,
    n_samples: int,
    device: str = "cuda"
) -> Dict[str, float]:
    """
    Fast Fisher estimation for trajectory logging.
    
    Only computes mean Fisher per group, not full diagonal.
    Uses fewer samples than full estimation for speed.
    
    Args:
        model: The model to estimate Fisher for
        dataloader: Dataloader providing samples
        n_samples: Number of samples to use
        device: Device to run on
        
    Returns:
        Dictionary mapping group names to mean Fisher values
    """
    model.eval()
    
    # Get parameter groups
    param_groups = model.get_parameter_groups()
    
    # Initialize accumulators for squared gradients (just scalars for means)
    fisher_accum = {name: 0.0 for name in param_groups.keys()}
    param_counts = {name: sum(p.numel() for p in params) 
                    for name, params in param_groups.items()}
    
    n_accumulated = 0
    
    for x, y in dataloader:
        if n_accumulated >= n_samples:
            break
            
        x, y = x.to(device), y.to(device)
        batch_size = x.size(0)
        
        # Process samples
        for i in range(min(batch_size, n_samples - n_accumulated)):
            model.zero_grad()
            logits = model(x[i:i+1])
            loss = F.cross_entropy(logits, y[i:i+1])
            loss.backward()
            
            # Accumulate squared gradient sums per group
            for group_name, params in param_groups.items():
                for p in params:
                    if p.grad is not None:
                        fisher_accum[group_name] += (p.grad ** 2).sum().item()
            
            n_accumulated += 1
    
    # Compute means
    fisher_means = {}
    for name in param_groups.keys():
        if param_counts[name] > 0 and n_accumulated > 0:
            fisher_means[name] = fisher_accum[name] / (param_counts[name] * n_accumulated)
        else:
            fisher_means[name] = 0.0
    
    model.train()
    return fisher_means


def power_iteration_top_eigenvalue(
    model: nn.Module,
    dataloader: DataLoader,
    n_iters: int = 20,
    n_samples: int = 50,
    device: str = "cuda",
    tol: float = 1e-6
) -> float:
    """
    Estimate top Hessian eigenvalue via power iteration.
    
    Uses Hessian-vector products without materializing the full Hessian.
    This is the standard approach (PyHessian-style).
    
    Args:
        model: The model
        dataloader: Dataloader for computing Hessian
        n_iters: Number of power iteration steps
        n_samples: Number of samples for Hessian estimation
        device: Device to run on
        tol: Early stopping tolerance
        
    Returns:
        Estimated top eigenvalue (sharpness)
    """
    model.eval()
    
    # Initialize random vector
    v = [torch.randn_like(p).to(device) for p in model.parameters()]
    
    # Normalize
    v_norm = sum((vi ** 2).sum().item() for vi in v) ** 0.5
    v = [vi / v_norm for vi in v]
    
    prev_eigenvalue = 0.0
    
    for iteration in range(n_iters):
        # Compute Hessian-vector product: Hv
        hv = _hessian_vector_product(model, dataloader, v, n_samples, device)
        
        # Compute eigenvalue estimate: v^T Hv
        eigenvalue = sum((vi * hvi).sum().item() for vi, hvi in zip(v, hv))
        
        # Check convergence
        if abs(eigenvalue - prev_eigenvalue) < tol * max(abs(eigenvalue), 1.0):
            break
        prev_eigenvalue = eigenvalue
        
        # Update v = Hv / ||Hv||
        hv_norm = sum((hvi ** 2).sum().item() for hvi in hv) ** 0.5
        if hv_norm > 1e-10:
            v = [hvi / hv_norm for hvi in hv]
        else:
            break
    
    model.train()
    return max(eigenvalue, 0.0)  # Eigenvalue should be non-negative for loss Hessian


def _hessian_vector_product(
    model: nn.Module,
    dataloader: DataLoader,
    v: List[torch.Tensor],
    n_samples: int,
    device: str
) -> List[torch.Tensor]:
    """
    Compute Hessian-vector product Hv using finite differences.
    
    Uses the identity: Hv ≈ (∇L(θ+εv) - ∇L(θ-εv)) / (2ε)
    
    This is more stable than double backprop for our use case.
    """
    epsilon = 1e-4
    
    # Save original parameters
    original_params = [p.data.clone() for p in model.parameters()]
    
    # Compute gradient at θ + εv
    for p, vi in zip(model.parameters(), v):
        p.data.add_(vi, alpha=epsilon)
    
    grad_plus = _compute_gradient(model, dataloader, n_samples, device)
    
    # Compute gradient at θ - εv
    for p, orig, vi in zip(model.parameters(), original_params, v):
        p.data.copy_(orig)
        p.data.add_(vi, alpha=-epsilon)
    
    grad_minus = _compute_gradient(model, dataloader, n_samples, device)
    
    # Restore original parameters
    for p, orig in zip(model.parameters(), original_params):
        p.data.copy_(orig)
    
    # Hv = (grad_plus - grad_minus) / (2 * epsilon)
    hv = [(gp - gm) / (2 * epsilon) for gp, gm in zip(grad_plus, grad_minus)]
    
    return hv


def _compute_gradient(
    model: nn.Module,
    dataloader: DataLoader,
    n_samples: int,
    device: str
) -> List[torch.Tensor]:
    """Compute average gradient over n_samples."""
    model.zero_grad()
    
    total_loss = 0.0
    n_accumulated = 0
    
    for x, y in dataloader:
        if n_accumulated >= n_samples:
            break
            
        x, y = x.to(device), y.to(device)
        batch_size = min(x.size(0), n_samples - n_accumulated)
        
        logits = model(x[:batch_size])
        loss = F.cross_entropy(logits, y[:batch_size])
        total_loss += loss * batch_size
        n_accumulated += batch_size
    
    if n_accumulated > 0:
        avg_loss = total_loss / n_accumulated
        avg_loss.backward()
    
    grads = [p.grad.clone() if p.grad is not None else torch.zeros_like(p) 
             for p in model.parameters()]
    
    return grads


def sample_trajectory_metrics(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    step: int,
    train_loss: float,
    val_acc: float,
    config: TrajectoryConfig,
    device: str = "cuda"
) -> TrajectoryMetrics:
    """
    Sample all trajectory metrics at a training step.
    
    Args:
        model: The model being trained
        train_loader: Training dataloader (for Fisher/Hessian)
        val_loader: Validation dataloader (unused here, val_acc passed in)
        step: Current training step
        train_loss: Current training loss
        val_acc: Current validation accuracy
        config: Trajectory configuration
        device: Device to run on
        
    Returns:
        TrajectoryMetrics snapshot
    """
    # Compute weight norms
    weight_norms = compute_weight_norms(model)
    
    # Compute fast Fisher means
    fisher_means = estimate_fisher_fast(
        model, train_loader, config.fisher_samples, device
    )
    
    # Compute top eigenvalue
    top_eig = power_iteration_top_eigenvalue(
        model, train_loader, 
        n_iters=config.eigenvalue_iters,
        n_samples=config.fisher_samples,
        device=device,
        tol=config.eigenvalue_tol
    )
    
    return TrajectoryMetrics(
        step=step,
        train_loss=train_loss,
        val_acc=val_acc,
        fisher_qk_mean=fisher_means.get("QK", 0.0),
        fisher_ov_mean=fisher_means.get("OV", 0.0),
        fisher_mlp_mean=fisher_means.get("MLP", 0.0),
        fisher_embed_mean=fisher_means.get("embed", 0.0),
        weight_norm_qk=weight_norms.get("QK", 0.0),
        weight_norm_ov=weight_norms.get("OV", 0.0),
        weight_norm_mlp=weight_norms.get("MLP", 0.0),
        weight_norm_embed=weight_norms.get("embed", 0.0),
        top_eigenvalue=top_eig
    )
