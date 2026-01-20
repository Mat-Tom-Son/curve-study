"""
Block-Diagonal Fisher Information Estimation
=============================================

Layer-wise block-diagonal Fisher estimation for validating diagonal Fisher
claims. Uses streaming eigenvalue estimation via power iteration to avoid
O(n²) memory requirements.

This module implements:
- Block Fisher estimation per layer-group (QK/OV/MLP)
- Top eigenvalue estimation for each block via power iteration
- Condition number estimation
- Comparison functions between diagonal and block Fisher
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from datetime import datetime
import json

from src.models import ModularAdditionTransformer


@dataclass
class BlockMetrics:
    """Metrics computed from a parameter group's Fisher block."""
    mean_fisher: float  # Mean diagonal Fisher (for comparison)
    top_eigenvalue: float  # Largest eigenvalue via power iteration
    condition_number: float  # λ_max / λ_min estimate
    n_params: int  # Number of parameters in this block
    
    def to_dict(self) -> dict:
        return {
            "mean_fisher": self.mean_fisher,
            "top_eigenvalue": self.top_eigenvalue,
            "condition_number": self.condition_number,
            "n_params": self.n_params
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> "BlockMetrics":
        return cls(**data)


@dataclass
class BlockFisherEstimate:
    """Block-diagonal Fisher with eigenvalue-based metrics."""
    layer_blocks: Dict[str, Dict[str, BlockMetrics]]  # layer -> group -> metrics
    calibration_size: int
    model_config: dict
    timestamp: str = ""
    
    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now().isoformat()
    
    def save(self, path: Path):
        """Save block Fisher estimate to JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        # Convert BlockMetrics to dicts
        layer_data = {}
        for layer_name, groups in self.layer_blocks.items():
            layer_data[layer_name] = {
                group_name: metrics.to_dict()
                for group_name, metrics in groups.items()
            }
        
        data = {
            "layer_blocks": layer_data,
            "calibration_size": self.calibration_size,
            "model_config": self.model_config,
            "timestamp": self.timestamp
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
    
    @classmethod
    def load(cls, path: Path) -> "BlockFisherEstimate":
        """Load block Fisher estimate from JSON."""
        with open(path) as f:
            data = json.load(f)
        
        # Convert dicts back to BlockMetrics
        layer_blocks = {}
        for layer_name, groups in data["layer_blocks"].items():
            layer_blocks[layer_name] = {
                group_name: BlockMetrics.from_dict(metrics)
                for group_name, metrics in groups.items()
            }
        
        return cls(
            layer_blocks=layer_blocks,
            calibration_size=data["calibration_size"],
            model_config=data["model_config"],
            timestamp=data["timestamp"]
        )
    
    def get_curvature_summary(self) -> Dict[str, Dict[str, float]]:
        """Get summary statistics across all layers."""
        summary = {}
        for layer_name, groups in self.layer_blocks.items():
            for group_name, metrics in groups.items():
                key = f"{layer_name}_{group_name}"
                summary[key] = {
                    "top_eigenvalue": metrics.top_eigenvalue,
                    "mean_fisher": metrics.mean_fisher,
                    "condition_number": metrics.condition_number
                }
        return summary
    
    def predict_safe_lr(self) -> Dict[str, float]:
        """
        Predict safe learning rate using block eigenvalues.
        
        Uses stability bound: η < 2/λ_max
        Returns per-group predictions using the maximum eigenvalue across layers.
        """
        predictions = {}
        
        # Aggregate by group type (QK, OV, MLP) across layers
        group_max_eig = {"QK": 0.0, "OV": 0.0, "MLP": 0.0}
        
        for layer_name, groups in self.layer_blocks.items():
            for group_name, metrics in groups.items():
                if group_name in group_max_eig:
                    group_max_eig[group_name] = max(
                        group_max_eig[group_name],
                        metrics.top_eigenvalue
                    )
        
        for group_name, max_eig in group_max_eig.items():
            if max_eig > 0:
                predictions[group_name] = 2.0 / max_eig
            else:
                predictions[group_name] = float('inf')
        
        return predictions


@dataclass
class BlockFisherConfig:
    """Configuration for block Fisher estimation."""
    enabled: bool = True
    eigenvalue_iters: int = 20  # Power iteration steps
    eigenvalue_tol: float = 1e-6  # Convergence tolerance
    n_samples: int = 100  # Calibration samples


def _compute_group_gradient(
    model: nn.Module,
    group_params: List[nn.Parameter],
    x: torch.Tensor,
    y: torch.Tensor,
    device: str
) -> torch.Tensor:
    """
    Compute gradient for a specific parameter group.
    
    Args:
        model: The model
        group_params: List of parameters in this group
        x, y: Input batch
        device: Device
        
    Returns:
        Concatenated flattened gradient vector
    """
    model.zero_grad()
    x, y = x.to(device), y.to(device)
    
    logits = model(x)
    loss = F.cross_entropy(logits, y)
    loss.backward()
    
    grads = []
    for p in group_params:
        if p.grad is not None:
            grads.append(p.grad.detach().flatten())
        else:
            grads.append(torch.zeros(p.numel(), device=device))
    
    return torch.cat(grads)


def _power_iteration_block(
    model: nn.Module,
    group_params: List[nn.Parameter],
    dataloader: DataLoader,
    n_samples: int,
    n_iters: int,
    device: str,
    tol: float = 1e-6
) -> Tuple[float, float]:
    """
    Estimate top eigenvalue of Fisher block via power iteration.
    
    The Fisher Information Matrix for a group is: F = E[gg^T]
    where g is the gradient vector for that group.
    
    Power iteration on F: v_{k+1} = Fv_k / ||Fv_k||
    We compute Fv = E[g(g^T v)] = E[(g^T v)g]
    
    Args:
        model: The model
        group_params: Parameters in this group
        dataloader: Data for Fisher estimation
        n_samples: Number of samples
        n_iters: Power iteration steps
        device: Device
        tol: Convergence tolerance
        
    Returns:
        Tuple of (top_eigenvalue, mean_diagonal_fisher)
    """
    model.eval()
    
    n_params = sum(p.numel() for p in group_params)
    
    # Initialize random vector
    v = torch.randn(n_params, device=device)
    v = v / v.norm()
    
    prev_eigenvalue = 0.0
    mean_diag_fisher = 0.0
    
    for iteration in range(n_iters):
        # Compute Fv = E[(g^T v)g]
        fv = torch.zeros(n_params, device=device)
        diag_accum = 0.0
        n_accumulated = 0
        
        for x, y in dataloader:
            if n_accumulated >= n_samples:
                break
            
            batch_size = min(x.size(0), n_samples - n_accumulated)
            
            for i in range(batch_size):
                # Get gradient for this sample
                g = _compute_group_gradient(
                    model, group_params, x[i:i+1], y[i:i+1], device
                )
                
                # Accumulate (g^T v)g for power iteration
                gtv = torch.dot(g, v)
                fv += gtv * g
                
                # Accumulate diagonal (g^2) for mean
                diag_accum += (g ** 2).sum().item()
                
                n_accumulated += 1
        
        if n_accumulated == 0:
            break
            
        fv = fv / n_accumulated
        mean_diag_fisher = diag_accum / (n_accumulated * n_params)
        
        # Eigenvalue estimate: v^T Fv
        eigenvalue = torch.dot(v, fv).item()
        
        # Check convergence
        if abs(eigenvalue - prev_eigenvalue) < tol * max(abs(eigenvalue), 1.0):
            break
        prev_eigenvalue = eigenvalue
        
        # Update v
        fv_norm = fv.norm().item()
        if fv_norm > 1e-10:
            v = fv / fv_norm
        else:
            break
    
    model.train()
    return max(eigenvalue, 0.0), mean_diag_fisher


def estimate_block_fisher(
    model: ModularAdditionTransformer,
    dataloader: DataLoader,
    n_samples: int,
    device: str = "cuda",
    n_eig_iters: int = 20,
    tol: float = 1e-6
) -> BlockFisherEstimate:
    """
    Estimate block-diagonal Fisher Information per layer-group.
    
    For each layer and each group (QK, OV, MLP), computes:
    - Top eigenvalue via power iteration
    - Mean diagonal Fisher for comparison
    - Condition number estimate (λ_max / mean as proxy for λ_max/λ_min)
    
    Args:
        model: The model
        dataloader: Dataloader for calibration
        n_samples: Number of samples
        device: Device
        n_eig_iters: Power iteration steps
        tol: Convergence tolerance
        
    Returns:
        BlockFisherEstimate with per-layer-group metrics
    """
    layer_groups = model.get_per_layer_parameter_groups()
    
    layer_blocks: Dict[str, Dict[str, BlockMetrics]] = {}
    
    for layer_name, groups in layer_groups.items():
        layer_blocks[layer_name] = {}
        
        for group_name, params in groups.items():
            n_params = sum(p.numel() for p in params)
            
            if n_params == 0:
                continue
            
            print(f"  Estimating block Fisher for {layer_name}/{group_name} ({n_params} params)...")
            
            # Power iteration for top eigenvalue
            top_eig, mean_diag = _power_iteration_block(
                model, params, dataloader, n_samples, n_eig_iters, device, tol
            )
            
            # Condition number estimate: λ_max / mean (as proxy)
            # In practice, mean diagonal ≈ trace/n ≈ average eigenvalue
            if mean_diag > 1e-10:
                cond_number = top_eig / mean_diag
            else:
                cond_number = 1.0
            
            layer_blocks[layer_name][group_name] = BlockMetrics(
                mean_fisher=mean_diag,
                top_eigenvalue=top_eig,
                condition_number=cond_number,
                n_params=n_params
            )
    
    return BlockFisherEstimate(
        layer_blocks=layer_blocks,
        calibration_size=n_samples,
        model_config=model.config.__dict__
    )


def compare_diagonal_vs_block(
    diag_estimate,  # FisherEstimate from fisher.py
    block_estimate: BlockFisherEstimate
) -> Dict[str, float]:
    """
    Compare diagonal Fisher to block Fisher estimates.
    
    Validates whether diagonal Fisher claims (e.g., QK > OV) hold
    when using block-diagonal Fisher with eigenvalue-based analysis.
    
    Args:
        diag_estimate: Diagonal Fisher estimate
        block_estimate: Block Fisher estimate
        
    Returns:
        Dictionary with comparison metrics
    """
    # Aggregate diagonal Fisher by group
    diag_by_group = {}
    for group_name in ["QK", "OV", "MLP"]:
        if group_name in diag_estimate.diagonal:
            diag_by_group[group_name] = diag_estimate.diagonal[group_name].mean().item()
    
    # Aggregate block eigenvalues by group (max across layers)
    block_by_group = {}
    for layer_name, groups in block_estimate.layer_blocks.items():
        for group_name, metrics in groups.items():
            if group_name not in block_by_group:
                block_by_group[group_name] = 0.0
            block_by_group[group_name] = max(
                block_by_group[group_name],
                metrics.top_eigenvalue
            )
    
    # Compare rankings
    comparison = {
        "diag_qk_mean": diag_by_group.get("QK", 0.0),
        "diag_ov_mean": diag_by_group.get("OV", 0.0),
        "diag_mlp_mean": diag_by_group.get("MLP", 0.0),
        "block_qk_max_eig": block_by_group.get("QK", 0.0),
        "block_ov_max_eig": block_by_group.get("OV", 0.0),
        "block_mlp_max_eig": block_by_group.get("MLP", 0.0),
    }
    
    # Check if diagonal QK > OV claim holds with block Fisher
    diag_qk_gt_ov = diag_by_group.get("QK", 0) > diag_by_group.get("OV", 0)
    block_qk_gt_ov = block_by_group.get("QK", 0) > block_by_group.get("OV", 0)
    
    comparison["diag_qk_gt_ov"] = diag_qk_gt_ov
    comparison["block_qk_gt_ov"] = block_qk_gt_ov
    comparison["ranking_agreement"] = diag_qk_gt_ov == block_qk_gt_ov
    
    return comparison
