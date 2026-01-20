"""
Tests for fine-tuning sweeps and instability detection.
"""

import pytest
import torch
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import ModelConfig, ModularAdditionTransformer
from src.data import get_dataloaders
from src.fisher import FisherEstimate
from src.finetuning import (
    InstabilityConfig,
    SweepConfig,
    SweepResult,
    FullSweepResults,
    classify_instability,
    find_critical_lr,
    run_finetune_sweep
)


class TestInstabilityConfig:
    """Tests for InstabilityConfig."""

    def test_default_config(self):
        """Test default configuration values."""
        config = InstabilityConfig()
        assert config.track_per_step_loss is True
        assert config.oscillation_window == 0.2
        assert config.divergence_threshold == 10.0
        assert config.collapse_accuracy_threshold == 0.60

    def test_custom_config(self):
        """Test custom configuration."""
        config = InstabilityConfig(
            track_per_step_loss=False,
            divergence_threshold=5.0
        )
        assert config.track_per_step_loss is False
        assert config.divergence_threshold == 5.0


class TestClassifyInstability:
    """Tests for classify_instability function."""

    @pytest.fixture
    def config(self):
        return InstabilityConfig()

    def test_stable_trajectory(self, config):
        """Test classification of stable training."""
        # Stable: decreasing loss, low oscillation
        trajectory = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
        mode, osc = classify_instability(trajectory, config)
        assert mode == "stable"
        assert osc < 0.5  # Low oscillation

    def test_divergent_trajectory(self, config):
        """Test classification of divergent training."""
        # Divergent: loss explodes
        trajectory = [1.0, 2.0, 5.0, 15.0, 50.0, 200.0]
        mode, osc = classify_instability(trajectory, config)
        assert mode == "divergent"

    def test_oscillatory_trajectory(self, config):
        """Test classification of oscillatory training."""
        # Oscillatory: high variance in tail
        trajectory = [1.0] * 50 + [0.5, 1.5, 0.6, 1.4, 0.7, 1.3, 0.8, 1.2, 0.9, 1.1]
        mode, osc = classify_instability(trajectory, config)
        # Should be oscillatory due to high variance in tail
        assert mode == "oscillatory" or osc > 0.1

    def test_nan_trajectory(self, config):
        """Test classification when NaN appears."""
        trajectory = [1.0, 0.8, float('nan')]
        mode, osc = classify_instability(trajectory, config)
        assert mode == "divergent"

    def test_inf_trajectory(self, config):
        """Test classification when Inf appears."""
        trajectory = [1.0, 0.8, float('inf')]
        mode, osc = classify_instability(trajectory, config)
        assert mode == "divergent"

    def test_empty_trajectory(self, config):
        """Test classification of empty trajectory."""
        trajectory = []
        mode, osc = classify_instability(trajectory, config)
        assert mode == "stable"
        assert osc == 0.0

    def test_single_element(self, config):
        """Test classification of single-element trajectory."""
        trajectory = [1.0]
        mode, osc = classify_instability(trajectory, config)
        assert mode == "stable"


class TestSweepResult:
    """Tests for SweepResult dataclass."""

    @pytest.fixture
    def sample_result(self):
        return SweepResult(
            learning_rate=0.01,
            accuracy_trajectory=[(0, 0.99), (10, 0.95), (20, 0.90)],
            final_accuracy=0.90,
            collapsed=False,
            collapse_step=None,
            loss_trajectory=[0.5, 0.4, 0.3, 0.2],
            oscillation_amplitude=0.05,
            failure_mode="stable",
            sharpness_at_failure=None
        )

    def test_to_dict(self, sample_result):
        """Test dictionary conversion."""
        d = sample_result.to_dict()
        assert d["learning_rate"] == 0.01
        assert d["failure_mode"] == "stable"
        assert d["oscillation_amplitude"] == 0.05
        assert len(d["loss_trajectory"]) == 4

    def test_from_dict(self, sample_result):
        """Test roundtrip serialization."""
        d = sample_result.to_dict()
        restored = SweepResult.from_dict(d)
        assert restored.learning_rate == sample_result.learning_rate
        assert restored.failure_mode == sample_result.failure_mode
        assert restored.loss_trajectory == sample_result.loss_trajectory


class TestFullSweepResults:
    """Tests for FullSweepResults."""

    @pytest.fixture
    def sample_results(self):
        return FullSweepResults(
            run_id="test_run",
            baseline_accuracy=0.99,
            sweep_results=[
                SweepResult(
                    learning_rate=0.1, accuracy_trajectory=[(0, 0.99)],
                    final_accuracy=0.5, collapsed=True, collapse_step=10,
                    loss_trajectory=[1.0, 5.0, 20.0], oscillation_amplitude=5.0,
                    failure_mode="divergent", sharpness_at_failure=None
                ),
                SweepResult(
                    learning_rate=0.01, accuracy_trajectory=[(0, 0.99)],
                    final_accuracy=0.95, collapsed=False, collapse_step=None,
                    loss_trajectory=[1.0, 0.5, 0.3], oscillation_amplitude=0.1,
                    failure_mode="stable", sharpness_at_failure=None
                )
            ],
            max_safe_lr=0.01,
            fisher_predicted_lr={"QK": 0.005, "OV": 0.01},
            failure_mode_counts={"stable": 1, "oscillatory": 0, "divergent": 1},
            critical_lr=0.03
        )

    def test_save_load(self, sample_results, tmp_path):
        """Test save/load roundtrip."""
        save_path = tmp_path / "sweep_results.json"
        sample_results.save(save_path)

        loaded = FullSweepResults.load(save_path)
        assert loaded.run_id == sample_results.run_id
        assert loaded.baseline_accuracy == sample_results.baseline_accuracy
        assert len(loaded.sweep_results) == 2
        assert loaded.failure_mode_counts == sample_results.failure_mode_counts

    def test_new_fields_in_save(self, sample_results, tmp_path):
        """Test that new fields are saved."""
        save_path = tmp_path / "sweep_results.json"
        sample_results.save(save_path)

        # Read JSON directly to verify fields
        import json
        with open(save_path) as f:
            data = json.load(f)
        
        assert "failure_mode_counts" in data
        assert "critical_lr" in data
        assert data["sweep_results"][0]["failure_mode"] == "divergent"


class TestFindCriticalLR:
    """Tests for find_critical_lr function."""

    def test_finds_transition(self):
        """Test finding transition between stable and unstable."""
        results = [
            SweepResult(learning_rate=0.1, accuracy_trajectory=[], final_accuracy=0.5,
                       collapsed=True, collapse_step=10, loss_trajectory=[],
                       oscillation_amplitude=0.0, failure_mode="divergent",
                       sharpness_at_failure=None),
            SweepResult(learning_rate=0.01, accuracy_trajectory=[], final_accuracy=0.95,
                       collapsed=False, collapse_step=None, loss_trajectory=[],
                       oscillation_amplitude=0.0, failure_mode="stable",
                       sharpness_at_failure=None),
        ]
        critical = find_critical_lr(results)
        # Should be geometric mean of 0.1 and 0.01 = 0.0316...
        assert critical is not None
        assert 0.01 < critical < 0.1

    def test_all_stable(self):
        """Test when all runs are stable."""
        results = [
            SweepResult(learning_rate=0.1, accuracy_trajectory=[], final_accuracy=0.95,
                       collapsed=False, collapse_step=None, loss_trajectory=[],
                       oscillation_amplitude=0.0, failure_mode="stable",
                       sharpness_at_failure=None),
            SweepResult(learning_rate=0.01, accuracy_trajectory=[], final_accuracy=0.95,
                       collapsed=False, collapse_step=None, loss_trajectory=[],
                       oscillation_amplitude=0.0, failure_mode="stable",
                       sharpness_at_failure=None),
        ]
        critical = find_critical_lr(results)
        assert critical == 0.1  # Highest stable LR

    def test_all_unstable(self):
        """Test when all runs are unstable."""
        results = [
            SweepResult(learning_rate=0.1, accuracy_trajectory=[], final_accuracy=0.5,
                       collapsed=True, collapse_step=10, loss_trajectory=[],
                       oscillation_amplitude=0.0, failure_mode="divergent",
                       sharpness_at_failure=None),
            SweepResult(learning_rate=0.01, accuracy_trajectory=[], final_accuracy=0.55,
                       collapsed=True, collapse_step=20, loss_trajectory=[],
                       oscillation_amplitude=0.0, failure_mode="oscillatory",
                       sharpness_at_failure=None),
        ]
        critical = find_critical_lr(results)
        # Should return first unstable (highest LR)
        assert critical == 0.1


class TestRunFinetuneSweep:
    """Integration tests for run_finetune_sweep."""

    @pytest.fixture
    def model_config(self):
        return ModelConfig(n_layers=1)

    @pytest.fixture
    def model_state(self, model_config):
        model = ModularAdditionTransformer(model_config)
        return model.state_dict()

    @pytest.fixture
    def loaders(self):
        return get_dataloaders(p=113, batch_size=32, seed=42)

    @pytest.fixture
    def fisher_estimate(self):
        return FisherEstimate(
            diagonal={
                "QK": torch.tensor([0.1, 0.2]),
                "OV": torch.tensor([0.05, 0.1]),
                "MLP": torch.tensor([0.02, 0.04])
            },
            calibration_size=100,
            model_config={"n_layers": 1},
            timestamp="2024-01-01T00:00:00"
        )

    @pytest.fixture
    def sweep_config(self):
        # Minimal sweep for fast testing
        return SweepConfig(
            learning_rates=[0.1, 0.001],
            n_steps=10,
            eval_every=5
        )

    def test_sweep_runs(self, model_state, model_config, sweep_config,
                        fisher_estimate, loaders):
        """Test that sweep completes without error."""
        train_loader, val_loader = loaders
        results = run_finetune_sweep(
            model_state=model_state,
            model_config=model_config,
            sweep_config=sweep_config,
            fisher_estimate=fisher_estimate,
            val_loader=val_loader,
            train_loader=train_loader,
            device="cpu"
        )
        assert results is not None
        assert len(results.sweep_results) == 2

    def test_sweep_has_loss_trajectory(self, model_state, model_config, sweep_config,
                                       fisher_estimate, loaders):
        """Test that loss trajectory is recorded."""
        train_loader, val_loader = loaders
        results = run_finetune_sweep(
            model_state=model_state,
            model_config=model_config,
            sweep_config=sweep_config,
            fisher_estimate=fisher_estimate,
            val_loader=val_loader,
            train_loader=train_loader,
            device="cpu"
        )
        for r in results.sweep_results:
            assert len(r.loss_trajectory) > 0

    def test_sweep_has_failure_modes(self, model_state, model_config, sweep_config,
                                     fisher_estimate, loaders):
        """Test that failure modes are assigned."""
        train_loader, val_loader = loaders
        results = run_finetune_sweep(
            model_state=model_state,
            model_config=model_config,
            sweep_config=sweep_config,
            fisher_estimate=fisher_estimate,
            val_loader=val_loader,
            train_loader=train_loader,
            device="cpu"
        )
        for r in results.sweep_results:
            assert r.failure_mode in ["stable", "oscillatory", "divergent"]

    def test_sweep_has_aggregate_counts(self, model_state, model_config, sweep_config,
                                        fisher_estimate, loaders):
        """Test that aggregate failure mode counts are computed."""
        train_loader, val_loader = loaders
        results = run_finetune_sweep(
            model_state=model_state,
            model_config=model_config,
            sweep_config=sweep_config,
            fisher_estimate=fisher_estimate,
            val_loader=val_loader,
            train_loader=train_loader,
            device="cpu"
        )
        assert results.failure_mode_counts is not None
        assert sum(results.failure_mode_counts.values()) == 2
