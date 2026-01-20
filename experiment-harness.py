"""
Experimentation Harness: Post-Hoc Curvature Estimation for Modification Safety
==============================================================================

This module provides the experimental infrastructure for testing whether 
diagonal Fisher Information can predict fine-tuning stability.

Directory Structure:
    experiments/
    ├── config/
    │   └── experiment_config.yaml
    ├── src/
    │   ├── models.py          # Transformer architecture
    │   ├── data.py            # Modular addition dataset
    │   ├── training.py        # Training loop with checkpointing
    │   ├── fisher.py          # Fisher Information estimation
    │   ├── finetuning.py      # Learning rate sweep experiments
    │   └── analysis.py        # Statistical analysis
    ├── scripts/
    │   ├── 01_train_models.py
    │   ├── 02_compute_fisher.py
    │   ├── 03_run_sweeps.py
    │   └── 04_analyze_results.py
    └── results/
        ├── checkpoints/
        ├── fisher/
        ├── sweeps/
        └── figures/
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import json
import hashlib
from datetime import datetime

# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class ModelConfig:
    """Transformer architecture configuration."""
    n_layers: int = 1
    d_model: int = 128
    n_heads: int = 4
    d_mlp: int = 512
    p: int = 113  # Modulus for addition task
    dropout: float = 0.0
    
    def __post_init__(self):
        assert self.d_model % self.n_heads == 0
        self.d_head = self.d_model // self.n_heads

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
class FisherConfig:
    """Fisher estimation parameters."""
    calibration_sizes: List[int] = field(default_factory=lambda: [100, 500, 1000])
    batch_size: int = 64
    
@dataclass
class SweepConfig:
    """Fine-tuning sweep parameters."""
    learning_rates: List[float] = field(default_factory=lambda: [
        1e-1, 5e-2, 1e-2, 5e-3, 1e-3, 5e-4, 1e-4, 5e-5, 1e-5
    ])
    n_steps: int = 100
    eval_every: int = 10

@dataclass
class ExperimentConfig:
    """Full experiment configuration."""
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    fisher: FisherConfig = field(default_factory=FisherConfig)
    sweep: SweepConfig = field(default_factory=SweepConfig)
    
    # Experiment grid
    depths: List[int] = field(default_factory=lambda: [1, 2, 4])
    seeds: List[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    
    def get_run_id(self, depth: int, seed: int) -> str:
        """Generate unique run identifier."""
        return f"depth{depth}_seed{seed}"
    
    def to_dict(self) -> dict:
        """Serialize for logging."""
        return {
            "model": self.model.__dict__,
            "training": self.training.__dict__,
            "fisher": {"calibration_sizes": self.fisher.calibration_sizes},
            "sweep": {"learning_rates": self.sweep.learning_rates, "n_steps": self.sweep.n_steps},
            "depths": self.depths,
            "seeds": self.seeds
        }

# =============================================================================
# DATA
# =============================================================================

class ModularAdditionDataset(Dataset):
    """Dataset for modular addition: (a, b) -> (a + b) mod p"""
    
    def __init__(self, p: int, split: str = "train", train_frac: float = 0.3, seed: int = 42):
        self.p = p
        
        # Generate all pairs
        all_pairs = [(a, b) for a in range(p) for b in range(p)]
        
        # Deterministic split
        rng = torch.Generator().manual_seed(seed)
        perm = torch.randperm(len(all_pairs), generator=rng).tolist()
        
        n_train = int(len(all_pairs) * train_frac)
        train_idx = set(perm[:n_train])
        
        if split == "train":
            self.pairs = [all_pairs[i] for i in perm[:n_train]]
        elif split == "val":
            self.pairs = [all_pairs[i] for i in perm[n_train:]]
        elif split == "all":
            self.pairs = all_pairs
        else:
            raise ValueError(f"Unknown split: {split}")
    
    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx):
        a, b = self.pairs[idx]
        target = (a + b) % self.p
        # Input: [a, b, =] as token indices
        # We'll use a, b directly and add p as the "=" token
        return torch.tensor([a, b, self.p]), torch.tensor(target)

def get_dataloaders(config: ExperimentConfig, seed: int) -> Tuple[DataLoader, DataLoader]:
    """Create train and validation dataloaders."""
    train_ds = ModularAdditionDataset(config.model.p, "train", seed=seed)
    val_ds = ModularAdditionDataset(config.model.p, "val", seed=seed)
    
    train_loader = DataLoader(
        train_ds, 
        batch_size=config.training.batch_size, 
        shuffle=True,
        generator=torch.Generator().manual_seed(seed)
    )
    val_loader = DataLoader(val_ds, batch_size=config.training.batch_size, shuffle=False)
    
    return train_loader, val_loader

# =============================================================================
# MODEL
# =============================================================================

class TransformerBlock(nn.Module):
    """Single transformer block with accessible QK/OV components."""
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        
        # Attention components (Geometry: QK, Slack: OV)
        self.W_Q = nn.Linear(config.d_model, config.d_model, bias=False)
        self.W_K = nn.Linear(config.d_model, config.d_model, bias=False)
        self.W_V = nn.Linear(config.d_model, config.d_model, bias=False)
        self.W_O = nn.Linear(config.d_model, config.d_model, bias=False)
        
        # MLP components (Slack)
        self.mlp_up = nn.Linear(config.d_model, config.d_mlp, bias=False)
        self.mlp_down = nn.Linear(config.d_mlp, config.d_model, bias=False)
        
        # LayerNorms
        self.ln1 = nn.LayerNorm(config.d_model)
        self.ln2 = nn.LayerNorm(config.d_model)
        
    def forward(self, x):
        B, T, D = x.shape
        
        # Attention
        x_norm = self.ln1(x)
        Q = self.W_Q(x_norm).view(B, T, self.config.n_heads, self.config.d_head).transpose(1, 2)
        K = self.W_K(x_norm).view(B, T, self.config.n_heads, self.config.d_head).transpose(1, 2)
        V = self.W_V(x_norm).view(B, T, self.config.n_heads, self.config.d_head).transpose(1, 2)
        
        attn = (Q @ K.transpose(-2, -1)) / (self.config.d_head ** 0.5)
        attn = F.softmax(attn, dim=-1)
        
        out = (attn @ V).transpose(1, 2).contiguous().view(B, T, D)
        out = self.W_O(out)
        x = x + out
        
        # MLP
        x_norm = self.ln2(x)
        mlp_out = self.mlp_down(F.gelu(self.mlp_up(x_norm)))
        x = x + mlp_out
        
        return x
    
    def get_parameter_groups(self) -> Dict[str, List[nn.Parameter]]:
        """Return parameters grouped by G×S decomposition."""
        return {
            "QK": [self.W_Q.weight, self.W_K.weight],  # Geometry
            "OV": [self.W_V.weight, self.W_O.weight],  # Slack (attention)
            "MLP": [self.mlp_up.weight, self.mlp_down.weight]  # Slack (MLP)
        }


class ModularAdditionTransformer(nn.Module):
    """Transformer for modular addition task."""
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        
        # Embedding (p tokens + 1 for "=" token)
        self.embed = nn.Embedding(config.p + 1, config.d_model)
        self.pos_embed = nn.Embedding(3, config.d_model)  # 3 positions: a, b, =
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.n_layers)
        ])
        
        # Output head
        self.ln_final = nn.LayerNorm(config.d_model)
        self.unembed = nn.Linear(config.d_model, config.p, bias=False)
        
    def forward(self, x):
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
        
        h = self.embed(x) + self.pos_embed(pos)
        
        for block in self.blocks:
            h = block(h)
        
        h = self.ln_final(h)
        logits = self.unembed(h[:, -1])  # Predict at "=" position
        
        return logits
    
    def get_parameter_groups(self) -> Dict[str, List[nn.Parameter]]:
        """Aggregate parameter groups across all blocks."""
        groups = {"QK": [], "OV": [], "MLP": [], "embed": [], "other": []}
        
        for block in self.blocks:
            block_groups = block.get_parameter_groups()
            for key in ["QK", "OV", "MLP"]:
                groups[key].extend(block_groups[key])
        
        groups["embed"] = [self.embed.weight, self.pos_embed.weight, self.unembed.weight]
        groups["other"] = [self.ln_final.weight, self.ln_final.bias]
        for block in self.blocks:
            groups["other"].extend([block.ln1.weight, block.ln1.bias, 
                                   block.ln2.weight, block.ln2.bias])
        
        return groups

# =============================================================================
# TRAINING
# =============================================================================

@dataclass
class TrainingState:
    """Checkpoint state for training."""
    step: int
    model_state: dict
    optimizer_state: dict
    best_val_acc: float
    convergence_steps: int  # Steps at convergence threshold
    train_losses: List[float]
    val_accs: List[float]
    config: dict
    
    def save(self, path: Path):
        torch.save({
            "step": self.step,
            "model_state": self.model_state,
            "optimizer_state": self.optimizer_state,
            "best_val_acc": self.best_val_acc,
            "convergence_steps": self.convergence_steps,
            "train_losses": self.train_losses,
            "val_accs": self.val_accs,
            "config": self.config
        }, path)
    
    @classmethod
    def load(cls, path: Path) -> "TrainingState":
        data = torch.load(path)
        return cls(**data)


def train_model(
    config: ExperimentConfig,
    depth: int,
    seed: int,
    output_dir: Path,
    device: str = "cuda"
) -> Tuple[ModularAdditionTransformer, TrainingState]:
    """Train a model to convergence with checkpointing."""
    
    # Setup
    torch.manual_seed(seed)
    model_config = ModelConfig(**{**config.model.__dict__, "n_layers": depth})
    model = ModularAdditionTransformer(model_config).to(device)
    
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.training.lr,
        weight_decay=config.training.weight_decay
    )
    
    train_loader, val_loader = get_dataloaders(config, seed)
    
    # Training state
    train_losses, val_accs = [], []
    convergence_steps = 0
    best_val_acc = 0.0
    
    run_id = config.get_run_id(depth, seed)
    checkpoint_dir = output_dir / "checkpoints" / run_id
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    # Training loop
    model.train()
    train_iter = iter(train_loader)
    
    for step in range(config.training.max_steps):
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
            val_acc = evaluate(model, val_loader, device)
            val_accs.append((step, val_acc))
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
            
            # Check convergence
            if val_acc >= config.training.convergence_threshold:
                convergence_steps += 100
            else:
                convergence_steps = 0
            
            print(f"[{run_id}] Step {step}: loss={loss.item():.4f}, val_acc={val_acc:.4f}, "
                  f"convergence_steps={convergence_steps}")
            
            # Checkpoint
            if step % config.training.checkpoint_every == 0:
                state = TrainingState(
                    step=step,
                    model_state=model.state_dict(),
                    optimizer_state=optimizer.state_dict(),
                    best_val_acc=best_val_acc,
                    convergence_steps=convergence_steps,
                    train_losses=train_losses,
                    val_accs=val_accs,
                    config=config.to_dict()
                )
                state.save(checkpoint_dir / f"step_{step:06d}.pt")
            
            # Stop if converged
            if convergence_steps >= config.training.convergence_patience:
                print(f"[{run_id}] Converged at step {step}")
                break
    
    # Save final checkpoint
    final_state = TrainingState(
        step=step,
        model_state=model.state_dict(),
        optimizer_state=optimizer.state_dict(),
        best_val_acc=best_val_acc,
        convergence_steps=convergence_steps,
        train_losses=train_losses,
        val_accs=val_accs,
        config=config.to_dict()
    )
    final_state.save(checkpoint_dir / "final.pt")
    
    return model, final_state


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

# =============================================================================
# FISHER ESTIMATION
# =============================================================================

@dataclass
class FisherEstimate:
    """Container for Fisher Information estimates."""
    diagonal: Dict[str, torch.Tensor]  # Per-parameter-group diagonal Fisher
    calibration_size: int
    model_config: dict
    timestamp: str
    
    def save(self, path: Path):
        torch.save({
            "diagonal": {k: v.cpu() for k, v in self.diagonal.items()},
            "calibration_size": self.calibration_size,
            "model_config": self.model_config,
            "timestamp": self.timestamp
        }, path)
    
    @classmethod
    def load(cls, path: Path) -> "FisherEstimate":
        data = torch.load(path)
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
    
    def predict_safe_lr(self, group_name: str = None) -> Dict[str, float]:
        """Predict safe learning rate based on stability bound: η < 2/λ_max."""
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
    """
    model.eval()
    
    # Initialize accumulators for each parameter
    fisher_accum = {name: torch.zeros_like(param) 
                    for name, param in model.named_parameters()}
    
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
    grouped_fisher = {}
    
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

# =============================================================================
# FINE-TUNING SWEEPS
# =============================================================================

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
        with open(path) as f:
            data = json.load(f)
        data["sweep_results"] = [SweepResult(**r) for r in data["sweep_results"]]
        return cls(**data)


def run_finetune_sweep(
    model_state: dict,
    model_config: ModelConfig,
    config: ExperimentConfig,
    fisher_estimate: FisherEstimate,
    val_loader: DataLoader,
    train_loader: DataLoader,
    device: str = "cuda"
) -> FullSweepResults:
    """
    Run learning rate sweep with optimizer state reset.
    
    For each learning rate:
    1. Load model weights (no optimizer state)
    2. Create fresh Adam optimizer
    3. Fine-tune for n_steps
    4. Track accuracy trajectory
    """
    results = []
    
    # Baseline accuracy
    model = ModularAdditionTransformer(model_config).to(device)
    model.load_state_dict(model_state)
    baseline_acc = evaluate(model, val_loader, device)
    
    # Randomize learning rate order
    lrs = config.sweep.learning_rates.copy()
    torch.manual_seed(config.training.seed)
    perm = torch.randperm(len(lrs)).tolist()
    lrs = [lrs[i] for i in perm]
    
    for lr in lrs:
        # Fresh model and optimizer
        model = ModularAdditionTransformer(model_config).to(device)
        model.load_state_dict(model_state)
        
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=config.training.weight_decay
        )
        
        # Fine-tune
        trajectory = [(0, baseline_acc)]
        collapsed = False
        collapse_step = None
        
        model.train()
        train_iter = iter(train_loader)
        
        for step in range(1, config.sweep.n_steps + 1):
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
            if step % config.sweep.eval_every == 0:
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
    
    # Sort results by learning rate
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

# =============================================================================
# ANALYSIS
# =============================================================================

def compute_prediction_accuracy(results: List[FullSweepResults]) -> Dict[str, float]:
    """
    Compute how well Fisher-predicted LRs match empirical safe LRs.
    """
    correct_predictions = 0
    total_predictions = 0
    
    for r in results:
        if r.max_safe_lr is None:
            continue
            
        # Use minimum predicted LR across groups as the overall prediction
        predicted_lr = min(r.fisher_predicted_lr.values())
        
        for sweep in r.sweep_results:
            # Prediction: should this LR be safe?
            predicted_safe = sweep.learning_rate <= predicted_lr
            actual_safe = not sweep.collapsed
            
            if predicted_safe == actual_safe:
                correct_predictions += 1
            total_predictions += 1
    
    return {
        "accuracy": correct_predictions / total_predictions if total_predictions > 0 else 0,
        "n_predictions": total_predictions
    }


def compute_gs_curvature_ratio(fisher_estimates: List[FisherEstimate]) -> Dict[str, float]:
    """
    Compute ratio of QK curvature to OV/MLP curvature.
    Tests H2: Geometry should have higher curvature than Slack.
    """
    qk_curvatures = []
    ov_curvatures = []
    mlp_curvatures = []
    
    for fe in fisher_estimates:
        if "QK" in fe.diagonal:
            qk_curvatures.append(fe.diagonal["QK"].mean().item())
        if "OV" in fe.diagonal:
            ov_curvatures.append(fe.diagonal["OV"].mean().item())
        if "MLP" in fe.diagonal:
            mlp_curvatures.append(fe.diagonal["MLP"].mean().item())
    
    return {
        "mean_qk": sum(qk_curvatures) / len(qk_curvatures) if qk_curvatures else 0,
        "mean_ov": sum(ov_curvatures) / len(ov_curvatures) if ov_curvatures else 0,
        "mean_mlp": sum(mlp_curvatures) / len(mlp_curvatures) if mlp_curvatures else 0,
        "qk_ov_ratio": (sum(qk_curvatures) / len(qk_curvatures)) / 
                       (sum(ov_curvatures) / len(ov_curvatures)) 
                       if qk_curvatures and ov_curvatures else 0,
        "qk_mlp_ratio": (sum(qk_curvatures) / len(qk_curvatures)) / 
                        (sum(mlp_curvatures) / len(mlp_curvatures))
                        if qk_curvatures and mlp_curvatures else 0
    }

# =============================================================================
# MAIN EXPERIMENT RUNNER
# =============================================================================

def run_full_experiment(config: ExperimentConfig, output_dir: Path, device: str = "cuda"):
    """
    Run the complete experiment:
    1. Train models at each depth × seed
    2. Compute Fisher estimates
    3. Run fine-tuning sweeps
    4. Analyze results
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save config
    with open(output_dir / "config.json", "w") as f:
        json.dump(config.to_dict(), f, indent=2)
    
    all_results = []
    all_fisher = []
    
    for depth in config.depths:
        for seed in config.seeds:
            run_id = config.get_run_id(depth, seed)
            print(f"\n{'='*60}")
            print(f"Running: {run_id}")
            print(f"{'='*60}")
            
            # 1. Train model
            print("\n[1/3] Training model...")
            model, train_state = train_model(config, depth, seed, output_dir, device)
            
            # 2. Compute Fisher for each calibration size
            print("\n[2/3] Computing Fisher estimates...")
            _, val_loader = get_dataloaders(config, seed)
            train_loader, _ = get_dataloaders(config, seed)
            
            for cal_size in config.fisher.calibration_sizes:
                print(f"  Calibration size: {cal_size}")
                fisher = estimate_fisher(model, val_loader, cal_size, device)
                
                fisher_path = output_dir / "fisher" / run_id / f"cal{cal_size}.pt"
                fisher_path.parent.mkdir(parents=True, exist_ok=True)
                fisher.save(fisher_path)
                
                all_fisher.append((run_id, cal_size, fisher))
                
                # Print summary
                summary = fisher.get_curvature_summary()
                for group, stats in summary.items():
                    print(f"    {group}: mean={stats['mean']:.4f}, max={stats['max']:.4f}")
            
            # 3. Run fine-tuning sweeps
            print("\n[3/3] Running fine-tuning sweeps...")
            model_config = ModelConfig(**{**config.model.__dict__, "n_layers": depth})
            
            for cal_size in config.fisher.calibration_sizes:
                # Load Fisher estimate
                fisher_path = output_dir / "fisher" / run_id / f"cal{cal_size}.pt"
                fisher = FisherEstimate.load(fisher_path)
                
                print(f"  Sweep with calibration size {cal_size}:")
                sweep_results = run_finetune_sweep(
                    model_state=train_state.model_state,
                    model_config=model_config,
                    config=config,
                    fisher_estimate=fisher,
                    val_loader=val_loader,
                    train_loader=train_loader,
                    device=device
                )
                sweep_results.run_id = f"{run_id}_cal{cal_size}"
                
                # Save results
                results_path = output_dir / "sweeps" / f"{run_id}_cal{cal_size}.json"
                results_path.parent.mkdir(parents=True, exist_ok=True)
                sweep_results.save(results_path)
                
                all_results.append(sweep_results)
                
                print(f"    Max safe LR: {sweep_results.max_safe_lr}")
                print(f"    Predicted LRs: {sweep_results.fisher_predicted_lr}")
    
    # 4. Aggregate analysis
    print("\n" + "="*60)
    print("ANALYSIS")
    print("="*60)
    
    # Prediction accuracy
    pred_acc = compute_prediction_accuracy(all_results)
    print(f"\nPrediction accuracy: {pred_acc['accuracy']:.2%} ({pred_acc['n_predictions']} predictions)")
    
    # G×S curvature ratio
    fisher_estimates = [f for _, _, f in all_fisher]
    gs_ratio = compute_gs_curvature_ratio(fisher_estimates)
    print(f"\nG×S Curvature Analysis:")
    print(f"  Mean QK curvature: {gs_ratio['mean_qk']:.4f}")
    print(f"  Mean OV curvature: {gs_ratio['mean_ov']:.4f}")
    print(f"  Mean MLP curvature: {gs_ratio['mean_mlp']:.4f}")
    print(f"  QK/OV ratio: {gs_ratio['qk_ov_ratio']:.2f}")
    print(f"  QK/MLP ratio: {gs_ratio['qk_mlp_ratio']:.2f}")
    
    # Save summary
    summary = {
        "prediction_accuracy": pred_acc,
        "gs_curvature": gs_ratio,
        "n_runs": len(all_results)
    }
    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nResults saved to: {output_dir}")
    return all_results, all_fisher


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run curvature-safety experiment")
    parser.add_argument("--output_dir", type=str, default="./results")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--depths", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args()
    
    config = ExperimentConfig(
        depths=args.depths,
        seeds=args.seeds
    )
    
    run_full_experiment(config, Path(args.output_dir), args.device)
