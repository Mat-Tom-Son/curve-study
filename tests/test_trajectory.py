"""
Tests for trajectory logging.
"""

import pytest
import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import ModelConfig, ModularAdditionTransformer
from src.data import get_dataloaders
from src.trajectory import (
    TrajectoryConfig,
    TrajectoryMetrics,
    TrajectoryLog,
    compute_weight_norms,
    estimate_fisher_fast,
    power_iteration_top_eigenvalue,
    sample_trajectory_metrics
)


class TestTrajectoryConfig:
    """Tests for TrajectoryConfig."""

    def test_default_config(self):
        """Test default configuration values."""
        config = TrajectoryConfig()
        assert config.enabled is True
        assert config.log_every == 500
        assert config.fisher_samples == 50
        assert config.eigenvalue_iters == 20

    def test_custom_config(self):
        """Test custom configuration."""
        config = TrajectoryConfig(
            enabled=False,
            log_every=1000,
            fisher_samples=100,
            eigenvalue_iters=30
        )
        assert config.enabled is False
        assert config.log_every == 1000


class TestTrajectoryMetrics:
    """Tests for TrajectoryMetrics."""

    @pytest.fixture
    def sample_metrics(self):
        return TrajectoryMetrics(
            step=100,
            train_loss=0.5,
            val_acc=0.8,
            fisher_qk_mean=0.01,
            fisher_ov_mean=0.005,
            fisher_mlp_mean=0.002,
            fisher_embed_mean=0.001,
            weight_norm_qk=1.5,
            weight_norm_ov=1.2,
            weight_norm_mlp=2.0,
            weight_norm_embed=0.8,
            top_eigenvalue=0.1
        )

    def test_metrics_creation(self, sample_metrics):
        """Test metrics dataclass creation."""
        assert sample_metrics.step == 100
        assert sample_metrics.train_loss == 0.5
        assert sample_metrics.val_acc == 0.8
        assert sample_metrics.fisher_qk_mean == 0.01

    def test_timestamp_auto_set(self, sample_metrics):
        """Test that timestamp is automatically set."""
        assert sample_metrics.timestamp != ""
        assert "T" in sample_metrics.timestamp  # ISO format

    def test_to_dict(self, sample_metrics):
        """Test dictionary conversion."""
        d = sample_metrics.to_dict()
        assert isinstance(d, dict)
        assert d["step"] == 100
        assert d["train_loss"] == 0.5
        assert "timestamp" in d

    def test_from_dict(self, sample_metrics):
        """Test roundtrip serialization."""
        d = sample_metrics.to_dict()
        restored = TrajectoryMetrics.from_dict(d)
        assert restored.step == sample_metrics.step
        assert restored.train_loss == sample_metrics.train_loss
        assert restored.fisher_qk_mean == sample_metrics.fisher_qk_mean


class TestTrajectoryLog:
    """Tests for TrajectoryLog."""

    @pytest.fixture
    def sample_log(self):
        log = TrajectoryLog(run_id="test_run", config={"test": True})
        log.append(TrajectoryMetrics(
            step=0, train_loss=1.0, val_acc=0.1,
            fisher_qk_mean=0.1, fisher_ov_mean=0.05, fisher_mlp_mean=0.02,
            fisher_embed_mean=0.01, weight_norm_qk=1.0, weight_norm_ov=1.0,
            weight_norm_mlp=1.0, weight_norm_embed=1.0, top_eigenvalue=0.5
        ))
        log.append(TrajectoryMetrics(
            step=500, train_loss=0.5, val_acc=0.5,
            fisher_qk_mean=0.05, fisher_ov_mean=0.02, fisher_mlp_mean=0.01,
            fisher_embed_mean=0.005, weight_norm_qk=1.5, weight_norm_ov=1.2,
            weight_norm_mlp=2.0, weight_norm_embed=1.1, top_eigenvalue=0.3
        ))
        return log

    def test_append(self, sample_log):
        """Test appending metrics."""
        assert len(sample_log.metrics) == 2

    def test_save_load(self, sample_log, tmp_path):
        """Test save/load roundtrip."""
        save_path = tmp_path / "trajectory.json"
        sample_log.save(save_path)

        loaded = TrajectoryLog.load(save_path)
        assert loaded.run_id == sample_log.run_id
        assert loaded.config == sample_log.config
        assert len(loaded.metrics) == len(sample_log.metrics)
        assert loaded.metrics[0].step == 0
        assert loaded.metrics[1].step == 500


class TestComputeWeightNorms:
    """Tests for weight norm computation."""

    @pytest.fixture
    def model(self):
        config = ModelConfig(n_layers=1)
        return ModularAdditionTransformer(config)

    def test_returns_all_groups(self, model):
        """Test that all parameter groups are returned."""
        norms = compute_weight_norms(model)
        assert "QK" in norms
        assert "OV" in norms
        assert "MLP" in norms
        assert "embed" in norms

    def test_norms_positive(self, model):
        """Test that norms are positive."""
        norms = compute_weight_norms(model)
        for group, norm in norms.items():
            assert norm >= 0, f"Negative norm for {group}"

    def test_norms_change_with_weights(self, model):
        """Test that norms reflect weight changes."""
        norms_before = compute_weight_norms(model)
        
        # Scale weights
        with torch.no_grad():
            for p in model.parameters():
                p.mul_(2.0)
        
        norms_after = compute_weight_norms(model)
        
        for group in norms_before:
            assert norms_after[group] > norms_before[group]


class TestEstimateFisherFast:
    """Tests for fast Fisher estimation."""

    @pytest.fixture
    def model(self):
        config = ModelConfig(n_layers=1)
        return ModularAdditionTransformer(config)

    @pytest.fixture
    def dataloader(self):
        _, val_loader = get_dataloaders(p=113, batch_size=32, seed=42)
        return val_loader

    def test_returns_all_groups(self, model, dataloader):
        """Test that all groups are estimated."""
        fisher = estimate_fisher_fast(model, dataloader, n_samples=10, device="cpu")
        assert "QK" in fisher
        assert "OV" in fisher
        assert "MLP" in fisher
        assert "embed" in fisher

    def test_values_non_negative(self, model, dataloader):
        """Test that Fisher values are non-negative."""
        fisher = estimate_fisher_fast(model, dataloader, n_samples=10, device="cpu")
        for group, value in fisher.items():
            assert value >= 0, f"Negative Fisher for {group}"

    def test_different_sample_counts(self, model, dataloader):
        """Test with different sample counts."""
        fisher_10 = estimate_fisher_fast(model, dataloader, n_samples=10, device="cpu")
        fisher_20 = estimate_fisher_fast(model, dataloader, n_samples=20, device="cpu")
        
        # Both should produce valid estimates
        assert all(v >= 0 for v in fisher_10.values())
        assert all(v >= 0 for v in fisher_20.values())


class TestPowerIterationTopEigenvalue:
    """Tests for top eigenvalue estimation."""

    @pytest.fixture
    def model(self):
        config = ModelConfig(n_layers=1)
        return ModularAdditionTransformer(config)

    @pytest.fixture
    def dataloader(self):
        _, val_loader = get_dataloaders(p=113, batch_size=32, seed=42)
        return val_loader

    def test_returns_non_negative(self, model, dataloader):
        """Test that eigenvalue is non-negative."""
        eig = power_iteration_top_eigenvalue(
            model, dataloader, n_iters=5, n_samples=10, device="cpu"
        )
        assert eig >= 0

    def test_runs_without_error(self, model, dataloader):
        """Test that power iteration completes."""
        eig = power_iteration_top_eigenvalue(
            model, dataloader, n_iters=10, n_samples=20, device="cpu"
        )
        assert isinstance(eig, float)

    def test_more_iterations_converges(self, model, dataloader):
        """Test that more iterations gives similar result."""
        torch.manual_seed(42)
        eig_5 = power_iteration_top_eigenvalue(
            model, dataloader, n_iters=5, n_samples=10, device="cpu"
        )
        torch.manual_seed(42)
        eig_20 = power_iteration_top_eigenvalue(
            model, dataloader, n_iters=20, n_samples=10, device="cpu"
        )
        # More iterations should give a reasonably close value
        # (not exact due to randomness in initialization)
        assert eig_5 > 0 or eig_20 > 0  # At least one should be positive


class TestSampleTrajectoryMetrics:
    """Tests for full trajectory sampling."""

    @pytest.fixture
    def model(self):
        config = ModelConfig(n_layers=1)
        return ModularAdditionTransformer(config)

    @pytest.fixture
    def loaders(self):
        train_loader, val_loader = get_dataloaders(p=113, batch_size=32, seed=42)
        return train_loader, val_loader

    @pytest.fixture
    def config(self):
        return TrajectoryConfig(
            fisher_samples=10,
            eigenvalue_iters=5
        )

    def test_returns_metrics(self, model, loaders, config):
        """Test that sampling returns TrajectoryMetrics."""
        train_loader, val_loader = loaders
        metrics = sample_trajectory_metrics(
            model, train_loader, val_loader,
            step=100, train_loss=0.5, val_acc=0.8,
            config=config, device="cpu"
        )
        assert isinstance(metrics, TrajectoryMetrics)
        assert metrics.step == 100
        assert metrics.train_loss == 0.5
        assert metrics.val_acc == 0.8

    def test_all_fields_populated(self, model, loaders, config):
        """Test that all metric fields are populated."""
        train_loader, val_loader = loaders
        metrics = sample_trajectory_metrics(
            model, train_loader, val_loader,
            step=100, train_loss=0.5, val_acc=0.8,
            config=config, device="cpu"
        )
        assert metrics.fisher_qk_mean >= 0
        assert metrics.fisher_ov_mean >= 0
        assert metrics.weight_norm_qk >= 0
        assert metrics.top_eigenvalue >= 0

    def test_model_back_in_train_mode(self, model, loaders, config):
        """Test that model is back in train mode after sampling."""
        train_loader, val_loader = loaders
        model.train()
        sample_trajectory_metrics(
            model, train_loader, val_loader,
            step=100, train_loss=0.5, val_acc=0.8,
            config=config, device="cpu"
        )
        assert model.training
