#!/usr/bin/env python
"""
01_train_models.py
==================

Train models at each depth × seed combination.
Saves checkpoints to results/checkpoints/
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import load_config, ExperimentConfig
from src.models import ModelConfig
from src.training import TrainingConfig, train_model


def main():
    parser = argparse.ArgumentParser(description="Train models for curvature study")
    parser.add_argument(
        "--config", type=str, default="config/experiment.yaml",
        help="Path to experiment config"
    )
    parser.add_argument(
        "--depths", type=int, nargs="+", default=None,
        help="Override depths to train (e.g., --depths 1 2)"
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=None,
        help="Override seeds to use (e.g., --seeds 0 1)"
    )
    parser.add_argument(
        "--max_steps", type=int, default=None,
        help="Override max training steps (for quick testing)"
    )
    parser.add_argument(
        "--device", type=str, default=None,
        help="Override device (cuda/cpu)"
    )
    args = parser.parse_args()

    # Load config
    config = load_config(Path(args.config))

    # Apply overrides
    if args.depths is not None:
        config.depths = args.depths
    if args.seeds is not None:
        config.seeds = args.seeds
    if args.max_steps is not None:
        config.training.max_steps = args.max_steps
    if args.device is not None:
        config.device = args.device

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Model Training")
    print("=" * 60)
    print(f"Depths: {config.depths}")
    print(f"Seeds: {config.seeds}")
    print(f"Device: {config.device}")
    print(f"Output: {output_dir}")
    print("=" * 60)

    for depth in config.depths:
        for seed in config.seeds:
            run_id = config.get_run_id(depth, seed)
            print(f"\n{'='*60}")
            print(f"Training: {run_id}")
            print(f"{'='*60}")

            # Create model config with correct depth
            model_config = ModelConfig(
                n_layers=depth,
                d_model=config.model.d_model,
                n_heads=config.model.n_heads,
                d_mlp=config.model.d_mlp,
                p=config.model.p,
                dropout=config.model.dropout
            )

            # Create training config with seed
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

            # Trajectory config
            trajectory_config = config.trajectory if config.trajectory.enabled else None

            model, state = train_model(
                model_config=model_config,
                training_config=training_config,
                output_dir=output_dir,
                run_id=run_id,
                device=config.device,
                trajectory_config=trajectory_config
            )

            print(f"[{run_id}] Final accuracy: {state.best_val_acc:.4f}")

    print("\n" + "=" * 60)
    print("Training complete!")
    print(f"Checkpoints saved to: {output_dir / 'checkpoints'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
