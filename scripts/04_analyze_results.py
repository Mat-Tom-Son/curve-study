#!/usr/bin/env python
"""
04_analyze_results.py
=====================

Aggregate results and compute hypothesis statistics.
Generates figures and summary report.
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import matplotlib.pyplot as plt
import numpy as np

from src.config import load_config
from src.fisher import FisherEstimate
from src.finetuning import FullSweepResults
from src.analysis import (
    compute_prediction_accuracy,
    compute_gs_curvature_ratio,
    compute_depth_validity,
    compute_correlation,
    save_summary
)


def load_all_results(output_dir: Path, config) -> tuple:
    """Load all Fisher estimates and sweep results."""
    fisher_estimates = []
    sweep_results = []

    for depth in config.depths:
        for seed in config.seeds:
            run_id = config.get_run_id(depth, seed)

            for cal_size in config.fisher.calibration_sizes:
                # Load Fisher
                fisher_path = output_dir / "fisher" / run_id / f"cal{cal_size}.pt"
                if fisher_path.exists():
                    fisher_estimates.append(FisherEstimate.load(fisher_path))

                # Load sweep results
                sweep_path = output_dir / "sweeps" / f"{run_id}_cal{cal_size}.json"
                if sweep_path.exists():
                    sweep_results.append(FullSweepResults.load(sweep_path))

    return fisher_estimates, sweep_results


def plot_curvature_comparison(gs_stats: dict, output_path: Path):
    """Plot G×S curvature comparison (H2)."""
    fig, ax = plt.subplots(figsize=(8, 5))

    groups = ["QK", "OV", "MLP"]
    means = [gs_stats.get(f"mean_{g.lower()}", 0) for g in groups]
    stds = [gs_stats.get(f"std_{g.lower()}", 0) for g in groups]

    colors = ["#e74c3c", "#3498db", "#2ecc71"]  # Red for G, blue/green for S

    bars = ax.bar(groups, means, yerr=stds, color=colors, capsize=5, alpha=0.8)

    ax.set_ylabel("Mean Fisher Curvature")
    ax.set_xlabel("Parameter Group")
    ax.set_title("Curvature by Parameter Group (H2: G×S Differentiation)")

    # Add annotations
    ax.axhline(y=0, color="black", linestyle="-", linewidth=0.5)

    # Add ratio annotations
    if means[0] > 0 and means[1] > 0:
        ax.text(
            0.5, 0.95,
            f"QK/OV ratio: {gs_stats.get('qk_ov_ratio', 0):.2f}",
            transform=ax.transAxes, ha="center", va="top",
            fontsize=10, style="italic"
        )

    plt.tight_layout()
    plt.savefig(output_path / "h2_curvature_comparison.png", dpi=150)
    plt.close()


def plot_depth_validity(depth_stats: dict, output_path: Path):
    """Plot prediction accuracy by depth (H3)."""
    fig, ax = plt.subplots(figsize=(8, 5))

    depths = sorted(depth_stats.keys())
    accuracies = [depth_stats[d]["accuracy"] * 100 for d in depths]
    n_preds = [depth_stats[d]["n_predictions"] for d in depths]

    bars = ax.bar(
        [str(d) for d in depths],
        accuracies,
        color="#9b59b6",
        alpha=0.8
    )

    ax.set_ylabel("Prediction Accuracy (%)")
    ax.set_xlabel("Model Depth (layers)")
    ax.set_title("Fisher Prediction Accuracy by Depth (H3)")
    ax.set_ylim(0, 100)

    # Add sample size annotations
    for bar, n in zip(bars, n_preds):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2,
            f"n={n}",
            ha="center", va="bottom", fontsize=9
        )

    plt.tight_layout()
    plt.savefig(output_path / "h3_depth_validity.png", dpi=150)
    plt.close()


def plot_lr_sweep_summary(sweep_results: list, output_path: Path):
    """Plot learning rate sweep summary."""
    fig, ax = plt.subplots(figsize=(10, 6))

    # Aggregate collapse rates by learning rate
    lr_collapse = {}
    for sr in sweep_results:
        for sweep in sr.sweep_results:
            lr = sweep.learning_rate
            if lr not in lr_collapse:
                lr_collapse[lr] = {"collapsed": 0, "total": 0}
            lr_collapse[lr]["total"] += 1
            if sweep.collapsed:
                lr_collapse[lr]["collapsed"] += 1

    # Sort by learning rate
    lrs = sorted(lr_collapse.keys(), reverse=True)
    collapse_rates = [
        lr_collapse[lr]["collapsed"] / lr_collapse[lr]["total"] * 100
        for lr in lrs
    ]

    ax.bar(
        range(len(lrs)),
        collapse_rates,
        color=["#e74c3c" if r > 50 else "#2ecc71" for r in collapse_rates],
        alpha=0.8
    )

    ax.set_xticks(range(len(lrs)))
    ax.set_xticklabels([f"{lr:.0e}" for lr in lrs], rotation=45, ha="right")
    ax.set_ylabel("Collapse Rate (%)")
    ax.set_xlabel("Learning Rate")
    ax.set_title("Collapse Rate by Learning Rate")
    ax.set_ylim(0, 100)

    plt.tight_layout()
    plt.savefig(output_path / "lr_sweep_summary.png", dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Analyze experiment results")
    parser.add_argument(
        "--config", type=str, default="config/experiment.yaml",
        help="Path to experiment config"
    )
    args = parser.parse_args()

    # Load config
    config = load_config(Path(args.config))
    output_dir = Path(config.output_dir)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Results Analysis")
    print("=" * 60)

    # Load all results
    print("\nLoading results...")
    fisher_estimates, sweep_results = load_all_results(output_dir, config)
    print(f"  Loaded {len(fisher_estimates)} Fisher estimates")
    print(f"  Loaded {len(sweep_results)} sweep results")

    if not sweep_results:
        print("\nNo results found! Run the experiments first.")
        return

    # Compute statistics
    print("\nComputing statistics...")

    # H1: Curvature-stability correlation
    correlation = compute_correlation(fisher_estimates, sweep_results)
    print(f"\n[H1] Curvature-Stability Correlation:")
    print(f"  Pearson r: {correlation['pearson_r']:.3f}")
    print(f"  Samples: {correlation['n_samples']}")
    if correlation["pearson_r"] < -0.5:
        print("  → H1 SUPPORTED (r < -0.5)")
    else:
        print("  → H1 NOT SUPPORTED")

    # H2: G×S differentiation
    gs_curvature = compute_gs_curvature_ratio(fisher_estimates)
    print(f"\n[H2] G×S Curvature Differentiation:")
    print(f"  Mean QK curvature: {gs_curvature['mean_qk']:.6f}")
    print(f"  Mean OV curvature: {gs_curvature['mean_ov']:.6f}")
    print(f"  Mean MLP curvature: {gs_curvature['mean_mlp']:.6f}")
    print(f"  QK/OV ratio: {gs_curvature['qk_ov_ratio']:.2f}")
    if gs_curvature["qk_ov_ratio"] > 1:
        print("  → H2 SUPPORTED (QK > OV)")
    else:
        print("  → H2 NOT SUPPORTED")

    # H3: Depth-dependent validity
    depth_validity = compute_depth_validity(sweep_results, config.depths)
    print(f"\n[H3] Depth-Dependent Validity:")
    for depth, stats in sorted(depth_validity.items()):
        print(f"  Depth {depth}: accuracy={stats['accuracy']:.1%}, n={stats['n_predictions']}")

    # Overall prediction accuracy
    pred_accuracy = compute_prediction_accuracy(sweep_results)
    print(f"\nOverall Prediction Accuracy: {pred_accuracy['accuracy']:.1%}")
    print(f"  ({pred_accuracy['n_correct']}/{pred_accuracy['n_predictions']} correct)")

    # Failure mode analysis
    failure_counts = {"stable": 0, "oscillatory": 0, "divergent": 0}
    for res in sweep_results:
        if hasattr(res, 'failure_mode_counts') and res.failure_mode_counts:
            for mode, count in res.failure_mode_counts.items():
                failure_counts[mode] = failure_counts.get(mode, 0) + count
    
    total_failures = sum(failure_counts.values())
    if total_failures > 0:
        print(f"\nEdge-of-Stability Analysis (Failure Modes):")
        print(f"  Stable:      {failure_counts['stable']:3d} ({100*failure_counts['stable']/total_failures:.1f}%)")
        print(f"  Oscillatory: {failure_counts['oscillatory']:3d} ({100*failure_counts['oscillatory']/total_failures:.1f}%)")
        print(f"  Divergent:   {failure_counts['divergent']:3d} ({100*failure_counts['divergent']/total_failures:.1f}%)")

    # Generate figures
    print("\nGenerating figures...")
    plot_curvature_comparison(gs_curvature, figures_dir)
    print(f"  Saved: h2_curvature_comparison.png")

    plot_depth_validity(depth_validity, figures_dir)
    print(f"  Saved: h3_depth_validity.png")

    plot_lr_sweep_summary(sweep_results, figures_dir)
    print(f"  Saved: lr_sweep_summary.png")

    # Save summary
    summary_path = output_dir / "analysis_summary.json"
    save_summary(
        prediction_accuracy=pred_accuracy,
        gs_curvature=gs_curvature,
        depth_validity=depth_validity,
        correlation=correlation,
        output_path=summary_path
    )
    print(f"\nSaved summary to: {summary_path}")

    print("\n" + "=" * 60)
    print("Analysis complete!")
    print(f"Figures saved to: {figures_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
