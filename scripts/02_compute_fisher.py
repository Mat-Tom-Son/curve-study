#!/usr/bin/env python
"""
02_compute_fisher.py
====================

Compute Fisher Information estimates for all trained models.
Saves estimates to results/fisher/
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from src.config import load_config
from src.models import ModelConfig, ModularAdditionTransformer
from src.data import get_dataloaders
from src.training import TrainingState
from src.fisher import estimate_fisher
from src.fisher_block import estimate_block_fisher, compare_diagonal_vs_block


def main():
    parser = argparse.ArgumentParser(description="Compute Fisher estimates")
    parser.add_argument(
        "--config", type=str, default="config/experiment.yaml",
        help="Path to experiment config"
    )
    parser.add_argument(
        "--depths", type=int, nargs="+", default=None,
        help="Override depths to process"
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=None,
        help="Override seeds to process"
    )
    parser.add_argument(
        "--device", type=str, default=None,
        help="Override device"
    )
    args = parser.parse_args()

    # Load config
    config = load_config(Path(args.config))

    if args.depths is not None:
        config.depths = args.depths
    if args.seeds is not None:
        config.seeds = args.seeds
    if args.device is not None:
        config.device = args.device

    output_dir = Path(config.output_dir)

    print("=" * 60)
    print("Fisher Information Estimation")
    print("=" * 60)
    print(f"Calibration sizes: {config.fisher.calibration_sizes}")
    print(f"Device: {config.device}")
    print("=" * 60)

    for depth in config.depths:
        for seed in config.seeds:
            run_id = config.get_run_id(depth, seed)
            print(f"\n{'='*60}")
            print(f"Processing: {run_id}")
            print(f"{'='*60}")

            # Load checkpoint
            checkpoint_path = output_dir / "checkpoints" / run_id / "final.pt"
            if not checkpoint_path.exists():
                print(f"  [SKIP] Checkpoint not found: {checkpoint_path}")
                continue

            state = TrainingState.load(checkpoint_path)

            # Create model
            model_config = ModelConfig(
                n_layers=depth,
                d_model=config.model.d_model,
                n_heads=config.model.n_heads,
                d_mlp=config.model.d_mlp,
                p=config.model.p,
                dropout=config.model.dropout
            )
            model = ModularAdditionTransformer(model_config).to(config.device)
            model.load_state_dict(state.model_state)

            # Get validation loader
            _, val_loader = get_dataloaders(
                p=config.model.p,
                batch_size=config.fisher.batch_size,
                seed=seed
            )

            # Compute Fisher for each calibration size
            for cal_size in config.fisher.calibration_sizes:
                print(f"  Calibration size: {cal_size}")

                fisher = estimate_fisher(
                    model=model,
                    dataloader=val_loader,
                    n_samples=cal_size,
                    device=config.device
                )

                # Save
                fisher_path = output_dir / "fisher" / run_id / f"cal{cal_size}.pt"
                fisher.save(fisher_path)

                # Print summary
                summary = fisher.get_curvature_summary()
                for group, stats in summary.items():
                    print(f"    {group}: mean={stats['mean']:.6f}, max={stats['max']:.6f}")

                # Print predicted LRs
                predicted = fisher.predict_safe_lr()
                print(f"    Predicted safe LRs: {predicted}")

            # Block Fisher estimation (if enabled)
            if config.block_fisher.enabled:
                print(f"\n  Computing block Fisher for {run_id}...")
                block_estimate = estimate_block_fisher(
                    model=model,
                    dataloader=val_loader,
                    n_samples=config.block_fisher.n_samples,
                    device=config.device,
                    n_eig_iters=config.block_fisher.eigenvalue_iters
                )
                
                block_path = output_dir / "block_fisher" / f"{run_id}_block.json"
                block_estimate.save(block_path)
                
                summary = block_estimate.get_curvature_summary()
                print("    Block Fisher summary:")
                for group, stats in summary.items():
                    print(f"      {group}: top_eig={stats['top_eigenvalue']:.6f}")

    print("\n" + "=" * 60)
    print("Fisher estimation complete!")
    print(f"Estimates saved to: {output_dir / 'fisher'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
