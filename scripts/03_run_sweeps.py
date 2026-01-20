#!/usr/bin/env python
"""
03_run_sweeps.py
================

Run learning rate sweeps with optimizer state reset.
Saves results to results/sweeps/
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
from src.fisher import FisherEstimate
from src.finetuning import SweepConfig, run_finetune_sweep


def main():
    parser = argparse.ArgumentParser(description="Run fine-tuning sweeps")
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
        "--calibration_sizes", type=int, nargs="+", default=None,
        help="Override calibration sizes"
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
    if args.calibration_sizes is not None:
        config.fisher.calibration_sizes = args.calibration_sizes
    if args.device is not None:
        config.device = args.device

    output_dir = Path(config.output_dir)

    print("=" * 60)
    print("Fine-Tuning Sweeps")
    print("=" * 60)
    print(f"Learning rates: {config.sweep.learning_rates}")
    print(f"Steps per sweep: {config.sweep.n_steps}")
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

            # Create model config
            model_config = ModelConfig(
                n_layers=depth,
                d_model=config.model.d_model,
                n_heads=config.model.n_heads,
                d_mlp=config.model.d_mlp,
                p=config.model.p,
                dropout=config.model.dropout
            )

            # Get data loaders
            train_loader, val_loader = get_dataloaders(
                p=config.model.p,
                batch_size=config.training.batch_size,
                seed=seed
            )

            # Run sweeps for each calibration size
            for cal_size in config.fisher.calibration_sizes:
                # Load Fisher estimate
                fisher_path = output_dir / "fisher" / run_id / f"cal{cal_size}.pt"
                if not fisher_path.exists():
                    print(f"  [SKIP] Fisher not found: {fisher_path}")
                    continue

                fisher = FisherEstimate.load(fisher_path)

                print(f"\n  Sweep with calibration size {cal_size}:")

                sweep_results = run_finetune_sweep(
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
                sweep_results.run_id = f"{run_id}_cal{cal_size}"

                # Save results
                results_path = output_dir / "sweeps" / f"{run_id}_cal{cal_size}.json"
                sweep_results.save(results_path)

                print(f"    Max safe LR: {sweep_results.max_safe_lr}")
                print(f"    Critical LR: {sweep_results.critical_lr}")
                if sweep_results.failure_mode_counts:
                    print(f"    Failure modes: {sweep_results.failure_mode_counts}")
                print(f"    Predicted LRs: {sweep_results.fisher_predicted_lr}")

    print("\n" + "=" * 60)
    print("Sweeps complete!")
    print(f"Results saved to: {output_dir / 'sweeps'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
