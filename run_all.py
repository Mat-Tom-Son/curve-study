#!/usr/bin/env python
"""
run_all.py
==========

Complete experimental pipeline with progress logging and intermediate analysis.
Runs all four stages with clever insights along the way.

Usage:
    python run_all.py                    # Full experiment
    python run_all.py --quick            # Quick test (1 depth, 1 seed)
    python run_all.py --resume           # Resume from last completed stage
"""

import argparse
import sys
import time
import json
from pathlib import Path
from datetime import datetime, timedelta
from typing import List, Tuple, Dict, Optional
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

import torch
from src.config import load_config, ExperimentConfig
from src.models import ModelConfig, ModularAdditionTransformer
from src.data import get_dataloaders
from src.training import TrainingConfig, TrainingState, train_model, evaluate
from src.trajectory import TrajectoryConfig, TrajectoryLog
from src.fisher import FisherConfig, FisherEstimate, estimate_fisher
from src.fisher_block import BlockFisherEstimate, estimate_block_fisher, compare_diagonal_vs_block
from src.finetuning import SweepConfig, FullSweepResults, run_finetune_sweep, InstabilityConfig
from src.analysis import (
    compute_prediction_accuracy,
    compute_gs_curvature_ratio,
    compute_depth_validity,
    compute_correlation,
    save_summary
)

# =============================================================================
# PRETTY PRINTING
# =============================================================================

def banner(text: str, char: str = "=", width: int = 70):
    """Print a banner."""
    print(f"\n{char * width}")
    print(f" {text}")
    print(f"{char * width}")


def section(text: str):
    """Print a section header."""
    print(f"\n{'─' * 50}")
    print(f"  {text}")
    print(f"{'─' * 50}")


def bullet(text: str, indent: int = 0):
    """Print a bullet point."""
    print(f"{'  ' * indent}• {text}")


def success(text: str):
    """Print success message."""
    print(f"  ✓ {text}")


def insight(title: str, content: str):
    """Print an insight box."""
    print(f"\n  ╭{'─' * 60}╮")
    print(f"  │ 💡 {title:<56} │")
    print(f"  ├{'─' * 60}┤")
    for line in content.split('\n'):
        print(f"  │ {line:<58} │")
    print(f"  ╰{'─' * 60}╯")


def format_time(seconds: float) -> str:
    """Format seconds into human-readable time."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        return f"{seconds/60:.1f}m"
    else:
        return f"{seconds/3600:.1f}h"


def progress_bar(current: int, total: int, prefix: str = "", width: int = 30) -> str:
    """Generate a progress bar string."""
    filled = int(width * current / total)
    bar = "█" * filled + "░" * (width - filled)
    percent = current / total * 100
    return f"{prefix} [{bar}] {percent:5.1f}% ({current}/{total})"


# =============================================================================
# STAGE 1: TRAINING
# =============================================================================

def stage_train(config: ExperimentConfig, output_dir: Path) -> Dict:
    """Train all models with grokking detection."""
    banner("STAGE 1: MODEL TRAINING", "═")
    
    total_runs = len(config.depths) * len(config.seeds)
    print(f"\n  Training {total_runs} models ({len(config.depths)} depths × {len(config.seeds)} seeds)")
    print(f"  Max steps per model: {config.training.max_steps:,}")
    print(f"  Device: {config.device}")
    
    results = []
    start_time = time.time()
    completed = 0
    
    for depth in config.depths:
        for seed in config.seeds:
            run_id = config.get_run_id(depth, seed)
            
            # Check if already trained
            checkpoint_path = output_dir / "checkpoints" / run_id / "final.pt"
            if checkpoint_path.exists():
                print(f"\n  [SKIP] {run_id} - already trained")
                state = TrainingState.load(checkpoint_path)
                results.append({
                    "run_id": run_id,
                    "depth": depth,
                    "seed": seed,
                    "final_acc": state.best_val_acc,
                    "steps": state.step,
                    "grokked": state.best_val_acc > 0.99
                })
                completed += 1
                continue
            
            section(f"Training: {run_id}")
            run_start = time.time()
            
            # Create configs
            model_config = ModelConfig(
                n_layers=depth,
                d_model=config.model.d_model,
                n_heads=config.model.n_heads,
                d_mlp=config.model.d_mlp,
                p=config.model.p,
                dropout=config.model.dropout
            )
            training_config = TrainingConfig(
                lr=config.training.lr,
                weight_decay=config.training.weight_decay,
                batch_size=config.training.batch_size,
                max_steps=config.training.max_steps,
                convergence_threshold=config.training.convergence_threshold,
                convergence_patience=config.training.convergence_patience,
                checkpoint_every=config.training.checkpoint_every,
                seed=seed
            )
            
            # Trajectory config (from loaded config)
            trajectory_config = config.trajectory if config.trajectory.enabled else None
            
            model, state = train_model(
                model_config=model_config,
                training_config=training_config,
                output_dir=output_dir,
                run_id=run_id,
                device=config.device,
                trajectory_config=trajectory_config
            )
            
            run_time = time.time() - run_start
            grokked = state.best_val_acc > 0.99
            
            results.append({
                "run_id": run_id,
                "depth": depth,
                "seed": seed,
                "final_acc": state.best_val_acc,
                "steps": state.step,
                "grokked": grokked,
                "time": run_time
            })
            
            completed += 1
            print(f"\n  {progress_bar(completed, total_runs, 'Overall')}")
            trajectory_status = f" | 📈 Trajectory: {len(state.trajectory_metrics) if state.trajectory_metrics else 0} samples" if trajectory_config else ""
            print(f"  Time: {format_time(run_time)} | Accuracy: {state.best_val_acc:.2%} | {'🎯 GROKKED!' if grokked else '⏳ Not converged'}{trajectory_status}")
    
    total_time = time.time() - start_time
    
    # Training insights
    grokked_count = sum(1 for r in results if r["grokked"])
    if grokked_count > 0:
        avg_grok_steps = np.mean([r["steps"] for r in results if r["grokked"]])
        insight(
            "Grokking Analysis",
            f"{grokked_count}/{total_runs} models grokked\n"
            f"Average grokking step: {avg_grok_steps:,.0f}\n"
            f"This suggests memorization phase of ~{avg_grok_steps/2:,.0f} steps"
        )
    
    success(f"Training complete in {format_time(total_time)}")
    
    return {"results": results, "time": total_time}


# =============================================================================
# STAGE 2: FISHER ESTIMATION
# =============================================================================

def stage_fisher(config: ExperimentConfig, output_dir: Path) -> Dict:
    """Compute Fisher estimates with G×S analysis."""
    banner("STAGE 2: FISHER INFORMATION ESTIMATION", "═")
    
    total_estimates = len(config.depths) * len(config.seeds) * len(config.fisher.calibration_sizes)
    print(f"\n  Computing {total_estimates} estimates")
    print(f"  Calibration sizes: {config.fisher.calibration_sizes}")
    
    all_fisher = []
    gs_data = {"QK": [], "OV": [], "MLP": []}
    start_time = time.time()
    completed = 0
    
    for depth in config.depths:
        for seed in config.seeds:
            run_id = config.get_run_id(depth, seed)
            
            # Load checkpoint
            checkpoint_path = output_dir / "checkpoints" / run_id / "final.pt"
            if not checkpoint_path.exists():
                print(f"\n  [SKIP] {run_id} - no checkpoint")
                continue
            
            state = TrainingState.load(checkpoint_path)
            
            # Create model
            model_config = ModelConfig(
                n_layers=depth,
                d_model=config.model.d_model,
                n_heads=config.model.n_heads,
                d_mlp=config.model.d_mlp,
                p=config.model.p
            )
            model = ModularAdditionTransformer(model_config).to(config.device)
            model.load_state_dict(state.model_state)
            
            _, val_loader = get_dataloaders(
                p=config.model.p,
                batch_size=config.fisher.batch_size,
                seed=seed
            )
            
            for cal_size in config.fisher.calibration_sizes:
                fisher_path = output_dir / "fisher" / run_id / f"cal{cal_size}.pt"
                
                if fisher_path.exists():
                    fisher = FisherEstimate.load(fisher_path)
                else:
                    fisher = estimate_fisher(model, val_loader, cal_size, config.device)
                    fisher.save(fisher_path)
                
                all_fisher.append({"run_id": run_id, "cal_size": cal_size, "fisher": fisher})
                
                # Collect G×S data
                for group in ["QK", "OV", "MLP"]:
                    if group in fisher.diagonal:
                        gs_data[group].append(fisher.diagonal[group].mean().item())
                
                completed += 1
                print(f"\r  {progress_bar(completed, total_estimates, 'Estimating')}", end="")
            
            # Block Fisher estimation (if enabled)
            if config.block_fisher.enabled:
                block_path = output_dir / "block_fisher" / f"{run_id}_block.json"
                if not block_path.exists():
                    print(f"\n  Computing block Fisher for {run_id}...")
                    block_estimate = estimate_block_fisher(
                        model=model,
                        dataloader=val_loader,
                        n_samples=config.block_fisher.n_samples,
                        device=config.device,
                        n_eig_iters=config.block_fisher.eigenvalue_iters
                    )
                    block_estimate.save(block_path)
    
    print()  # New line after progress bar
    
    total_time = time.time() - start_time
    
    # G×S insight
    if gs_data["QK"] and gs_data["OV"]:
        mean_qk = np.mean(gs_data["QK"])
        mean_ov = np.mean(gs_data["OV"])
        mean_mlp = np.mean(gs_data["MLP"])
        ratio = mean_qk / mean_ov if mean_ov > 0 else 0
        
        h2_status = "✓ SUPPORTED" if ratio > 1.0 else "✗ Not supported"
        insight(
            "H2: G×S Differentiation (Early Look)",
            f"Mean QK curvature:  {mean_qk:.6f}\n"
            f"Mean OV curvature:  {mean_ov:.6f}\n"
            f"Mean MLP curvature: {mean_mlp:.6f}\n"
            f"QK/OV ratio: {ratio:.2f}  →  {h2_status}"
        )
    
    # Block Fisher insight (if enabled)
    if config.block_fisher.enabled:
        block_count = len(list((output_dir / "block_fisher").glob("*.json"))) if (output_dir / "block_fisher").exists() else 0
        insight(
            "Block Fisher Validation",
            f"Block Fisher estimates computed: {block_count}\n"
            f"Uses power iteration for eigenvalues\n"
            f"See block_fisher/ for layer-wise curvature"
        )
    
    success(f"Fisher estimation complete in {format_time(total_time)}")
    
    return {"estimates": all_fisher, "gs_data": gs_data, "time": total_time}


# =============================================================================
# STAGE 3: FINE-TUNING SWEEPS
# =============================================================================

def stage_sweeps(config: ExperimentConfig, output_dir: Path) -> Dict:
    """Run learning rate sweeps with collapse detection."""
    banner("STAGE 3: FINE-TUNING SWEEPS", "═")
    
    total_sweeps = len(config.depths) * len(config.seeds) * len(config.fisher.calibration_sizes)
    print(f"\n  Running {total_sweeps} sweep experiments")
    print(f"  Learning rates: {len(config.sweep.learning_rates)} values from {config.sweep.learning_rates[-1]:.0e} to {config.sweep.learning_rates[0]:.0e}")
    print(f"  Steps per sweep: {config.sweep.n_steps}")
    
    all_results = []
    collapse_by_lr = {lr: {"collapsed": 0, "total": 0} for lr in config.sweep.learning_rates}
    start_time = time.time()
    completed = 0
    
    for depth in config.depths:
        for seed in config.seeds:
            run_id = config.get_run_id(depth, seed)
            
            # Load checkpoint
            checkpoint_path = output_dir / "checkpoints" / run_id / "final.pt"
            if not checkpoint_path.exists():
                continue
            
            state = TrainingState.load(checkpoint_path)
            
            model_config = ModelConfig(
                n_layers=depth,
                d_model=config.model.d_model,
                n_heads=config.model.n_heads,
                d_mlp=config.model.d_mlp,
                p=config.model.p
            )
            
            train_loader, val_loader = get_dataloaders(
                p=config.model.p,
                batch_size=config.training.batch_size,
                seed=seed
            )
            
            for cal_size in config.fisher.calibration_sizes:
                sweep_path = output_dir / "sweeps" / f"{run_id}_cal{cal_size}.json"
                fisher_path = output_dir / "fisher" / run_id / f"cal{cal_size}.pt"
                
                if sweep_path.exists():
                    results = FullSweepResults.load(sweep_path)
                else:
                    if not fisher_path.exists():
                        continue
                    
                    fisher = FisherEstimate.load(fisher_path)
                    
                    print(f"\n  Sweep: {run_id} cal{cal_size}")
                    results = run_finetune_sweep(
                        model_state=state.model_state,
                        model_config=model_config,
                        sweep_config=config.sweep,
                        fisher_estimate=fisher,
                        val_loader=val_loader,
                        train_loader=train_loader,
                        weight_decay=config.training.weight_decay,
                        seed=seed,
                        device=config.device,
                        instability_config=config.instability
                    )
                    results.run_id = f"{run_id}_cal{cal_size}"
                    results.save(sweep_path)
                
                all_results.append(results)
                
                # Track collapse rates
                for sweep in results.sweep_results:
                    lr = sweep.learning_rate
                    collapse_by_lr[lr]["total"] += 1
                    if sweep.collapsed:
                        collapse_by_lr[lr]["collapsed"] += 1
                
                completed += 1
                print(f"\r  {progress_bar(completed, total_sweeps, 'Sweeping')}", end="")
    
    print()
    
    total_time = time.time() - start_time
    
    # Collapse insight
    sorted_lrs = sorted(collapse_by_lr.keys(), reverse=True)
    safe_lrs = [lr for lr in sorted_lrs if collapse_by_lr[lr]["total"] > 0 and 
                collapse_by_lr[lr]["collapsed"] / collapse_by_lr[lr]["total"] < 0.5]
    dangerous_lrs = [lr for lr in sorted_lrs if collapse_by_lr[lr]["total"] > 0 and 
                    collapse_by_lr[lr]["collapsed"] / collapse_by_lr[lr]["total"] >= 0.5]
    
    insight(
        "Collapse Landscape",
        f"Safe LRs (< 50% collapse):     {[f'{lr:.0e}' for lr in safe_lrs[:3]]}\n"
        f"Dangerous LRs (≥ 50% collapse): {[f'{lr:.0e}' for lr in dangerous_lrs[:3]]}\n"
        f"Critical threshold appears near: {safe_lrs[0]:.0e}" if safe_lrs else "All LRs caused collapse!"
    )
    
    # Failure mode insight (new)
    failure_mode_counts = {"stable": 0, "oscillatory": 0, "divergent": 0}
    for result in all_results:
        if result.failure_mode_counts:
            for mode, count in result.failure_mode_counts.items():
                failure_mode_counts[mode] += count
    
    total_runs = sum(failure_mode_counts.values())
    if total_runs > 0:
        insight(
            "Edge-of-Stability Analysis",
            f"Stable runs:      {failure_mode_counts['stable']:3d} ({100*failure_mode_counts['stable']/total_runs:.0f}%)\n"
            f"Oscillatory runs: {failure_mode_counts['oscillatory']:3d} ({100*failure_mode_counts['oscillatory']/total_runs:.0f}%)\n"
            f"Divergent runs:   {failure_mode_counts['divergent']:3d} ({100*failure_mode_counts['divergent']/total_runs:.0f}%)"
        )
    
    success(f"Sweeps complete in {format_time(total_time)}")
    
    return {"results": all_results, "collapse_by_lr": collapse_by_lr, "time": total_time}


# =============================================================================
# STAGE 4: ANALYSIS
# =============================================================================

def stage_analyze(config: ExperimentConfig, output_dir: Path) -> Dict:
    """Full statistical analysis with hypothesis testing."""
    banner("STAGE 4: ANALYSIS & HYPOTHESIS TESTING", "═")
    
    import matplotlib.pyplot as plt
    
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    
    # Load all data
    print("\n  Loading experimental data...")
    
    fisher_estimates = []
    sweep_results = []
    
    for depth in config.depths:
        for seed in config.seeds:
            run_id = config.get_run_id(depth, seed)
            
            for cal_size in config.fisher.calibration_sizes:
                fisher_path = output_dir / "fisher" / run_id / f"cal{cal_size}.pt"
                sweep_path = output_dir / "sweeps" / f"{run_id}_cal{cal_size}.json"
                
                if fisher_path.exists():
                    fisher_estimates.append(FisherEstimate.load(fisher_path))
                if sweep_path.exists():
                    sweep_results.append(FullSweepResults.load(sweep_path))
    
    print(f"  Loaded {len(fisher_estimates)} Fisher estimates, {len(sweep_results)} sweep results")
    
    # Hypothesis tests
    section("HYPOTHESIS TESTS")
    
    # H1: Curvature-stability correlation
    correlation = compute_correlation(fisher_estimates, sweep_results)
    h1_pass = correlation.get("pearson_r", 0) < -0.5
    print(f"\n  H1: Curvature-Stability Correspondence")
    print(f"      Pearson r = {correlation.get('pearson_r', 0):.3f}")
    print(f"      Samples: {correlation.get('n_samples', 0)}")
    print(f"      Result: {'✓ SUPPORTED' if h1_pass else '✗ Not supported'} (threshold: r < -0.5)")
    
    # H2: G×S differentiation
    gs_stats = compute_gs_curvature_ratio(fisher_estimates)
    h2_pass = gs_stats.get("qk_ov_ratio", 0) > 1.0
    print(f"\n  H2: G×S Differentiation")
    print(f"      QK/OV ratio = {gs_stats.get('qk_ov_ratio', 0):.2f}")
    print(f"      QK/MLP ratio = {gs_stats.get('qk_mlp_ratio', 0):.2f}")
    print(f"      Result: {'✓ SUPPORTED' if h2_pass else '✗ Not supported'} (threshold: ratio > 1.0)")
    
    # H3: Depth-dependent validity
    depth_stats = compute_depth_validity(sweep_results, config.depths)
    accuracies = [depth_stats[d]["accuracy"] for d in sorted(depth_stats.keys())]
    h3_pass = len(accuracies) >= 2 and accuracies[0] > accuracies[-1]
    print(f"\n  H3: Depth-Dependent Validity")
    for d in sorted(depth_stats.keys()):
        print(f"      Depth {d}: {depth_stats[d]['accuracy']:.1%} accuracy")
    print(f"      Result: {'✓ SUPPORTED' if h3_pass else '✗ Not supported'} (validity decreases with depth)")
    
    # Overall prediction accuracy
    pred_acc = compute_prediction_accuracy(sweep_results)
    print(f"\n  Overall Prediction Accuracy: {pred_acc['accuracy']:.1%}")
    print(f"      ({pred_acc.get('n_correct', 0)}/{pred_acc.get('n_predictions', 0)} correct)")
    
    # Generate figures
    section("GENERATING FIGURES")
    
    # Figure 1: G×S Curvature Comparison
    fig, ax = plt.subplots(figsize=(8, 5))
    groups = ["QK", "OV", "MLP"]
    means = [gs_stats.get(f"mean_{g.lower()}", 0) for g in groups]
    stds = [gs_stats.get(f"std_{g.lower()}", 0) for g in groups]
    colors = ["#e74c3c", "#3498db", "#2ecc71"]
    ax.bar(groups, means, yerr=stds, color=colors, capsize=5, alpha=0.8)
    ax.set_ylabel("Mean Fisher Curvature")
    ax.set_title("H2: G×S Curvature Differentiation")
    ax.axhline(y=0, color="black", linewidth=0.5)
    plt.tight_layout()
    plt.savefig(figures_dir / "h2_curvature_comparison.png", dpi=150)
    plt.close()
    success("Saved h2_curvature_comparison.png")
    
    # Figure 2: Depth Validity
    fig, ax = plt.subplots(figsize=(8, 5))
    depths = sorted(depth_stats.keys())
    accs = [depth_stats[d]["accuracy"] * 100 for d in depths]
    ax.bar([str(d) for d in depths], accs, color="#9b59b6", alpha=0.8)
    ax.set_ylabel("Prediction Accuracy (%)")
    ax.set_xlabel("Model Depth (layers)")
    ax.set_title("H3: Prediction Accuracy by Depth")
    ax.set_ylim(0, 100)
    plt.tight_layout()
    plt.savefig(figures_dir / "h3_depth_validity.png", dpi=150)
    plt.close()
    success("Saved h3_depth_validity.png")
    
    # Figure 3: LR Collapse Heatmap
    if sweep_results:
        fig, ax = plt.subplots(figsize=(10, 6))
        lrs = sorted(set(s.learning_rate for sr in sweep_results for s in sr.sweep_results), reverse=True)
        
        collapse_rates = []
        for lr in lrs:
            total = sum(1 for sr in sweep_results for s in sr.sweep_results if s.learning_rate == lr)
            collapsed = sum(1 for sr in sweep_results for s in sr.sweep_results if s.learning_rate == lr and s.collapsed)
            collapse_rates.append(collapsed / total * 100 if total > 0 else 0)
        
        colors_lr = ["#e74c3c" if r > 50 else "#2ecc71" for r in collapse_rates]
        ax.bar(range(len(lrs)), collapse_rates, color=colors_lr, alpha=0.8)
        ax.set_xticks(range(len(lrs)))
        ax.set_xticklabels([f"{lr:.0e}" for lr in lrs], rotation=45, ha="right")
        ax.set_ylabel("Collapse Rate (%)")
        ax.set_xlabel("Learning Rate")
        ax.set_title("Collapse Rate by Learning Rate")
        ax.set_ylim(0, 100)
        ax.axhline(y=50, color="black", linestyle="--", alpha=0.5, label="50% threshold")
        plt.tight_layout()
        plt.savefig(figures_dir / "collapse_by_lr.png", dpi=150)
        plt.close()
        success("Saved collapse_by_lr.png")
    
    # Save summary
    summary = {
        "H1_curvature_stability": {
            "pearson_r": correlation.get("pearson_r", 0),
            "n_samples": correlation.get("n_samples", 0),
            "supported": h1_pass
        },
        "H2_gs_differentiation": {
            "qk_ov_ratio": gs_stats.get("qk_ov_ratio", 0),
            "qk_mlp_ratio": gs_stats.get("qk_mlp_ratio", 0),
            "supported": h2_pass
        },
        "H3_depth_validity": {
            "by_depth": {str(k): v for k, v in depth_stats.items()},
            "supported": h3_pass
        },
        "overall_prediction_accuracy": pred_acc,
        "hypotheses_supported": sum([h1_pass, h2_pass, h3_pass]),
        "timestamp": datetime.now().isoformat()
    }
    
    with open(output_dir / "analysis_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    success("Saved analysis_summary.json")
    
    return summary


# =============================================================================
# MAIN
# =============================================================================

def print_final_summary(stage_times: Dict, analysis_summary: Dict):
    """Print beautiful final summary."""
    banner("🎉 EXPERIMENT COMPLETE", "═")
    
    total_time = sum(stage_times.values())
    
    print("\n  ┌─────────────────────────────────────────────────────────┐")
    print("  │                    TIMING SUMMARY                       │")
    print("  ├─────────────────────────────────────────────────────────┤")
    print(f"  │  Training:        {format_time(stage_times.get('train', 0)):>10}                         │")
    print(f"  │  Fisher:          {format_time(stage_times.get('fisher', 0)):>10}                         │")
    print(f"  │  Sweeps:          {format_time(stage_times.get('sweeps', 0)):>10}                         │")
    print(f"  │  Analysis:        {format_time(stage_times.get('analyze', 0)):>10}                         │")
    print("  ├─────────────────────────────────────────────────────────┤")
    print(f"  │  TOTAL:           {format_time(total_time):>10}                         │")
    print("  └─────────────────────────────────────────────────────────┘")
    
    print("\n  ┌─────────────────────────────────────────────────────────┐")
    print("  │                  HYPOTHESIS RESULTS                     │")
    print("  ├─────────────────────────────────────────────────────────┤")
    
    h1 = analysis_summary.get("H1_curvature_stability", {})
    h2 = analysis_summary.get("H2_gs_differentiation", {})
    h3 = analysis_summary.get("H3_depth_validity", {})
    
    h1_icon = "✓" if h1.get("supported") else "✗"
    h2_icon = "✓" if h2.get("supported") else "✗"
    h3_icon = "✓" if h3.get("supported") else "✗"
    
    print(f"  │  {h1_icon} H1: Curvature-Stability (r={h1.get('pearson_r', 0):.2f})              │")
    print(f"  │  {h2_icon} H2: G×S Differentiation (ratio={h2.get('qk_ov_ratio', 0):.2f})         │")
    print(f"  │  {h3_icon} H3: Depth-Dependent Validity                        │")
    print("  ├─────────────────────────────────────────────────────────┤")
    
    supported = analysis_summary.get("hypotheses_supported", 0)
    print(f"  │  Hypotheses Supported: {supported}/3                            │")
    print("  └─────────────────────────────────────────────────────────┘")
    
    acc = analysis_summary.get("overall_prediction_accuracy", {}).get("accuracy", 0)
    print(f"\n  📊 Overall Fisher Prediction Accuracy: {acc:.1%}")
    print(f"\n  📁 Results saved to: results/")
    print(f"  📈 Figures saved to: results/figures/")


def main():
    parser = argparse.ArgumentParser(
        description="Run complete curvature-safety experiment pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_all.py                  # Full experiment
  python run_all.py --quick          # Quick test (1 depth, 1 seed, 500 steps)
  python run_all.py --depths 1 2     # Only depths 1 and 2
  python run_all.py --resume         # Resume from last completed stage
        """
    )
    parser.add_argument("--config", type=str, default="config/experiment.yaml")
    parser.add_argument("--quick", action="store_true", help="Quick test mode")
    parser.add_argument("--depths", type=int, nargs="+", help="Override depths")
    parser.add_argument("--seeds", type=int, nargs="+", help="Override seeds")
    parser.add_argument("--max_steps", type=int, help="Override max training steps")
    parser.add_argument("--device", type=str, help="Override device")
    parser.add_argument("--resume", action="store_true", help="Resume from completed stages")
    args = parser.parse_args()
    
    # Load config
    config = load_config(Path(args.config))
    
    # Apply overrides
    if args.quick:
        config.depths = [1]
        config.seeds = [0]
        config.training.max_steps = 500
        config.fisher.calibration_sizes = [100]
    
    if args.depths:
        config.depths = args.depths
    if args.seeds:
        config.seeds = args.seeds
    if args.max_steps:
        config.training.max_steps = args.max_steps
    if args.device:
        config.device = args.device
    
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Print header
    banner("CURVATURE-SAFETY EXPERIMENT PIPELINE", "═")
    print(f"""
  Configuration:
    Depths:           {config.depths}
    Seeds:            {config.seeds}
    Max Steps:        {config.training.max_steps:,}
    Calibration:      {config.fisher.calibration_sizes}
    Device:           {config.device}
    Output:           {output_dir}
    
  Total runs:         {len(config.depths) * len(config.seeds)} training runs
                      {len(config.depths) * len(config.seeds) * len(config.fisher.calibration_sizes)} sweep experiments
""")
    
    stage_times = {}
    
    # Stage 1: Training
    train_result = stage_train(config, output_dir)
    stage_times["train"] = train_result["time"]
    
    # Stage 2: Fisher
    fisher_result = stage_fisher(config, output_dir)
    stage_times["fisher"] = fisher_result["time"]
    
    # Stage 3: Sweeps
    sweep_result = stage_sweeps(config, output_dir)
    stage_times["sweeps"] = sweep_result["time"]
    
    # Stage 4: Analysis
    start = time.time()
    analysis_summary = stage_analyze(config, output_dir)
    stage_times["analyze"] = time.time() - start
    
    # Final summary
    print_final_summary(stage_times, analysis_summary)


if __name__ == "__main__":
    main()
