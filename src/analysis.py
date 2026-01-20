"""
Analysis Utilities
==================

Statistical analysis functions for evaluating hypotheses H1-H3
and generating figures.
"""

import numpy as np
from typing import Dict, List, Optional
from pathlib import Path
import json

from src.fisher import FisherEstimate
from src.finetuning import FullSweepResults


def compute_prediction_accuracy(results: List[FullSweepResults]) -> Dict[str, float]:
    """
    Compute how well Fisher-predicted LRs match empirical safe LRs.

    For each sweep result, we check whether the Fisher prediction
    correctly classified each learning rate as safe or unsafe.

    Args:
        results: List of sweep results

    Returns:
        Dictionary with accuracy and count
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
        "n_predictions": total_predictions,
        "n_correct": correct_predictions
    }


def compute_gs_curvature_ratio(fisher_estimates: List[FisherEstimate]) -> Dict[str, float]:
    """
    Compute ratio of QK curvature to OV/MLP curvature.

    Tests H2: Geometry should have higher curvature than Slack.

    Args:
        fisher_estimates: List of Fisher estimates

    Returns:
        Dictionary with mean curvatures and ratios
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

    mean_qk = np.mean(qk_curvatures) if qk_curvatures else 0
    mean_ov = np.mean(ov_curvatures) if ov_curvatures else 0
    mean_mlp = np.mean(mlp_curvatures) if mlp_curvatures else 0

    return {
        "mean_qk": float(mean_qk),
        "mean_ov": float(mean_ov),
        "mean_mlp": float(mean_mlp),
        "std_qk": float(np.std(qk_curvatures)) if qk_curvatures else 0,
        "std_ov": float(np.std(ov_curvatures)) if ov_curvatures else 0,
        "std_mlp": float(np.std(mlp_curvatures)) if mlp_curvatures else 0,
        "qk_ov_ratio": float(mean_qk / mean_ov) if mean_ov > 0 else 0,
        "qk_mlp_ratio": float(mean_qk / mean_mlp) if mean_mlp > 0 else 0,
        "n_estimates": len(fisher_estimates)
    }


def compute_depth_validity(
    results: List[FullSweepResults],
    depths: List[int]
) -> Dict[int, Dict[str, float]]:
    """
    Compute prediction accuracy by depth.

    Tests H3: Predictive validity should decrease with depth.

    Args:
        results: List of sweep results
        depths: List of depths to analyze

    Returns:
        Dictionary mapping depth to accuracy statistics
    """
    by_depth: Dict[int, List[FullSweepResults]] = {d: [] for d in depths}

    for r in results:
        # Parse depth from run_id (format: "depth{d}_seed{s}_cal{c}")
        for d in depths:
            if f"depth{d}_" in r.run_id:
                by_depth[d].append(r)
                break

    validity = {}
    for depth, depth_results in by_depth.items():
        if depth_results:
            acc = compute_prediction_accuracy(depth_results)
            validity[depth] = {
                "accuracy": acc["accuracy"],
                "n_predictions": acc["n_predictions"],
                "n_runs": len(depth_results)
            }
        else:
            validity[depth] = {
                "accuracy": 0,
                "n_predictions": 0,
                "n_runs": 0
            }

    return validity


def compute_correlation(
    fisher_estimates: List[FisherEstimate],
    sweep_results: List[FullSweepResults]
) -> Dict[str, float]:
    """
    Compute correlation between Fisher curvature and max safe LR.

    Tests H1: Negative correlation expected.

    Args:
        fisher_estimates: List of Fisher estimates
        sweep_results: Corresponding sweep results

    Returns:
        Correlation statistics
    """
    # Match estimates to results by calibration size
    curvatures = []
    safe_lrs = []

    for fe, sr in zip(fisher_estimates, sweep_results):
        if sr.max_safe_lr is not None:
            # Use max curvature across all groups
            max_curvature = max(
                fe.diagonal[g].max().item()
                for g in fe.diagonal.keys()
            )
            curvatures.append(np.log(max_curvature + 1e-8))
            safe_lrs.append(np.log(sr.max_safe_lr))

    if len(curvatures) < 2:
        return {
            "pearson_r": 0,
            "n_samples": len(curvatures),
            "valid": False
        }

    # Pearson correlation
    curvatures = np.array(curvatures)
    safe_lrs = np.array(safe_lrs)

    r = np.corrcoef(curvatures, safe_lrs)[0, 1]

    return {
        "pearson_r": float(r),
        "n_samples": len(curvatures),
        "valid": True
    }


def save_summary(
    prediction_accuracy: Dict[str, float],
    gs_curvature: Dict[str, float],
    depth_validity: Dict[int, Dict[str, float]],
    correlation: Dict[str, float],
    output_path: Path
):
    """Save analysis summary to JSON."""
    summary = {
        "H1_curvature_stability": {
            "correlation": correlation,
            "interpretation": "H1 supported" if correlation.get("pearson_r", 0) < -0.5 else "H1 not supported"
        },
        "H2_gs_differentiation": {
            "curvature_stats": gs_curvature,
            "interpretation": "H2 supported" if gs_curvature.get("qk_ov_ratio", 0) > 1 else "H2 not supported"
        },
        "H3_depth_validity": {
            "by_depth": depth_validity,
            "interpretation": "Pending full analysis"
        },
        "overall_prediction_accuracy": prediction_accuracy
    }

    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2)

    return summary
