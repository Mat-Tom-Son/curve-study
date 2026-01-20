"""
Tests for Fisher Information estimation.
"""

import pytest
import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import ModelConfig, ModularAdditionTransformer
from src.data import get_dataloaders
from src.fisher import FisherConfig, FisherEstimate, estimate_fisher


class TestFisherConfig:
    """Tests for FisherConfig."""

    def test_default_config(self):
        """Test default configuration."""
        config = FisherConfig()
        assert config.calibration_sizes == [100, 500, 1000]
        assert config.batch_size == 64


class TestFisherEstimation:
    """Tests for Fisher estimation."""

    @pytest.fixture
    def model(self):
        config = ModelConfig(n_layers=1)
        return ModularAdditionTransformer(config)

    @pytest.fixture
    def dataloader(self):
        _, val_loader = get_dataloaders(p=113, batch_size=32, seed=42)
        return val_loader

    def test_estimate_runs(self, model, dataloader):
        """Test that Fisher estimation runs without error."""
        fisher = estimate_fisher(
            model=model,
            dataloader=dataloader,
            n_samples=50,
            device="cpu"
        )

        assert fisher is not None
        assert isinstance(fisher, FisherEstimate)

    def test_estimate_has_all_groups(self, model, dataloader):
        """Test that all parameter groups are estimated."""
        fisher = estimate_fisher(
            model=model,
            dataloader=dataloader,
            n_samples=50,
            device="cpu"
        )

        assert "QK" in fisher.diagonal
        assert "OV" in fisher.diagonal
        assert "MLP" in fisher.diagonal
        assert "embed" in fisher.diagonal

    def test_curvature_positive(self, model, dataloader):
        """Test that Fisher curvatures are non-negative."""
        fisher = estimate_fisher(
            model=model,
            dataloader=dataloader,
            n_samples=50,
            device="cpu"
        )

        for group, diag in fisher.diagonal.items():
            assert (diag >= 0).all(), f"Negative curvature in {group}"

    def test_calibration_size_recorded(self, model, dataloader):
        """Test that calibration size is recorded correctly."""
        fisher = estimate_fisher(
            model=model,
            dataloader=dataloader,
            n_samples=50,
            device="cpu"
        )

        assert fisher.calibration_size == 50


class TestFisherEstimate:
    """Tests for FisherEstimate methods."""

    @pytest.fixture
    def fisher_estimate(self):
        return FisherEstimate(
            diagonal={
                "QK": torch.tensor([0.1, 0.2, 0.3]),
                "OV": torch.tensor([0.05, 0.1, 0.15]),
                "MLP": torch.tensor([0.02, 0.04, 0.06])
            },
            calibration_size=100,
            model_config={"n_layers": 1},
            timestamp="2024-01-01T00:00:00"
        )

    def test_curvature_summary(self, fisher_estimate):
        """Test curvature summary computation."""
        summary = fisher_estimate.get_curvature_summary()

        assert "QK" in summary
        assert "mean" in summary["QK"]
        assert "max" in summary["QK"]
        assert "min" in summary["QK"]

        # Check values
        assert abs(summary["QK"]["mean"] - 0.2) < 1e-6
        assert abs(summary["QK"]["max"] - 0.3) < 1e-6
        assert abs(summary["QK"]["min"] - 0.1) < 1e-6

    def test_predict_safe_lr(self, fisher_estimate):
        """Test safe learning rate prediction."""
        predictions = fisher_estimate.predict_safe_lr()

        assert "QK" in predictions
        assert "OV" in predictions
        assert "MLP" in predictions

        # η < 2/λ_max formula
        # QK max is 0.3, so prediction should be ~6.67
        assert abs(predictions["QK"] - 2.0/0.3) < 1e-4

    def test_predict_safe_lr_single_group(self, fisher_estimate):
        """Test prediction for single group."""
        predictions = fisher_estimate.predict_safe_lr("QK")

        assert "QK" in predictions
        assert len(predictions) == 1

    def test_save_load(self, fisher_estimate, tmp_path):
        """Test save/load roundtrip."""
        save_path = tmp_path / "fisher.pt"
        fisher_estimate.save(save_path)

        loaded = FisherEstimate.load(save_path)

        assert loaded.calibration_size == fisher_estimate.calibration_size
        assert loaded.model_config == fisher_estimate.model_config

        for group in fisher_estimate.diagonal:
            assert torch.allclose(
                loaded.diagonal[group],
                fisher_estimate.diagonal[group]
            )
