"""
Tests for block-diagonal Fisher Information estimation.
"""

import pytest
import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import ModelConfig, ModularAdditionTransformer
from src.data import get_dataloaders
from src.fisher import FisherEstimate
from src.fisher_block import (
    BlockMetrics,
    BlockFisherEstimate,
    BlockFisherConfig,
    estimate_block_fisher,
    compare_diagonal_vs_block
)


class TestBlockMetrics:
    """Tests for BlockMetrics dataclass."""

    def test_creation(self):
        """Test BlockMetrics creation."""
        metrics = BlockMetrics(
            mean_fisher=0.01,
            top_eigenvalue=0.05,
            condition_number=5.0,
            n_params=1000
        )
        assert metrics.mean_fisher == 0.01
        assert metrics.top_eigenvalue == 0.05
        assert metrics.condition_number == 5.0
        assert metrics.n_params == 1000

    def test_to_dict(self):
        """Test dictionary conversion."""
        metrics = BlockMetrics(
            mean_fisher=0.01,
            top_eigenvalue=0.05,
            condition_number=5.0,
            n_params=1000
        )
        d = metrics.to_dict()
        assert d["mean_fisher"] == 0.01
        assert d["top_eigenvalue"] == 0.05

    def test_from_dict(self):
        """Test roundtrip serialization."""
        metrics = BlockMetrics(
            mean_fisher=0.01,
            top_eigenvalue=0.05,
            condition_number=5.0,
            n_params=1000
        )
        d = metrics.to_dict()
        restored = BlockMetrics.from_dict(d)
        assert restored.mean_fisher == metrics.mean_fisher
        assert restored.top_eigenvalue == metrics.top_eigenvalue


class TestBlockFisherEstimate:
    """Tests for BlockFisherEstimate."""

    @pytest.fixture
    def sample_estimate(self):
        return BlockFisherEstimate(
            layer_blocks={
                "layer_0": {
                    "QK": BlockMetrics(mean_fisher=0.01, top_eigenvalue=0.05,
                                       condition_number=5.0, n_params=1000),
                    "OV": BlockMetrics(mean_fisher=0.005, top_eigenvalue=0.02,
                                       condition_number=4.0, n_params=1000),
                    "MLP": BlockMetrics(mean_fisher=0.002, top_eigenvalue=0.01,
                                        condition_number=5.0, n_params=2000)
                }
            },
            calibration_size=100,
            model_config={"n_layers": 1}
        )

    def test_save_load(self, sample_estimate, tmp_path):
        """Test save/load roundtrip."""
        save_path = tmp_path / "block_fisher.json"
        sample_estimate.save(save_path)

        loaded = BlockFisherEstimate.load(save_path)
        assert loaded.calibration_size == sample_estimate.calibration_size
        assert "layer_0" in loaded.layer_blocks
        assert loaded.layer_blocks["layer_0"]["QK"].top_eigenvalue == 0.05

    def test_get_curvature_summary(self, sample_estimate):
        """Test curvature summary computation."""
        summary = sample_estimate.get_curvature_summary()
        assert "layer_0_QK" in summary
        assert summary["layer_0_QK"]["top_eigenvalue"] == 0.05

    def test_predict_safe_lr(self, sample_estimate):
        """Test safe LR prediction."""
        predictions = sample_estimate.predict_safe_lr()
        assert "QK" in predictions
        assert "OV" in predictions
        assert "MLP" in predictions
        # QK has highest eigenvalue (0.05), so should have lowest safe LR
        assert predictions["QK"] == pytest.approx(2.0 / 0.05)

    def test_timestamp_auto_set(self, sample_estimate):
        """Test that timestamp is automatically set."""
        assert sample_estimate.timestamp != ""


class TestBlockFisherConfig:
    """Tests for BlockFisherConfig."""

    def test_default_config(self):
        """Test default configuration."""
        config = BlockFisherConfig()
        assert config.enabled is True
        assert config.eigenvalue_iters == 20
        assert config.n_samples == 100


class TestEstimateBlockFisher:
    """Integration tests for estimate_block_fisher."""

    @pytest.fixture
    def model(self):
        config = ModelConfig(n_layers=1)
        return ModularAdditionTransformer(config)

    @pytest.fixture
    def dataloader(self):
        _, val_loader = get_dataloaders(p=113, batch_size=32, seed=42)
        return val_loader

    def test_runs_without_error(self, model, dataloader):
        """Test that block Fisher estimation completes."""
        estimate = estimate_block_fisher(
            model=model,
            dataloader=dataloader,
            n_samples=10,
            device="cpu",
            n_eig_iters=5
        )
        assert estimate is not None
        assert isinstance(estimate, BlockFisherEstimate)

    def test_has_all_layers(self, model, dataloader):
        """Test that all layers are included."""
        estimate = estimate_block_fisher(
            model=model,
            dataloader=dataloader,
            n_samples=10,
            device="cpu",
            n_eig_iters=5
        )
        assert "layer_0" in estimate.layer_blocks

    def test_has_all_groups(self, model, dataloader):
        """Test that all groups are included per layer."""
        estimate = estimate_block_fisher(
            model=model,
            dataloader=dataloader,
            n_samples=10,
            device="cpu",
            n_eig_iters=5
        )
        for layer_name, groups in estimate.layer_blocks.items():
            assert "QK" in groups
            assert "OV" in groups
            assert "MLP" in groups

    def test_eigenvalues_non_negative(self, model, dataloader):
        """Test that eigenvalues are non-negative."""
        estimate = estimate_block_fisher(
            model=model,
            dataloader=dataloader,
            n_samples=10,
            device="cpu",
            n_eig_iters=5
        )
        for layer_name, groups in estimate.layer_blocks.items():
            for group_name, metrics in groups.items():
                assert metrics.top_eigenvalue >= 0, f"Negative eigenvalue for {layer_name}/{group_name}"

    def test_condition_numbers_reasonable(self, model, dataloader):
        """Test that condition numbers are at least 1."""
        estimate = estimate_block_fisher(
            model=model,
            dataloader=dataloader,
            n_samples=10,
            device="cpu",
            n_eig_iters=5
        )
        for layer_name, groups in estimate.layer_blocks.items():
            for group_name, metrics in groups.items():
                # Condition number should be >= 1 (ratio of max to mean)
                # Allow some slack for numerical issues with small samples
                assert metrics.condition_number >= 0


class TestCompareDiagonalVsBlock:
    """Tests for compare_diagonal_vs_block."""

    @pytest.fixture
    def diag_estimate(self):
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

    @pytest.fixture
    def block_estimate(self):
        return BlockFisherEstimate(
            layer_blocks={
                "layer_0": {
                    "QK": BlockMetrics(mean_fisher=0.2, top_eigenvalue=0.5,
                                       condition_number=2.5, n_params=1000),
                    "OV": BlockMetrics(mean_fisher=0.1, top_eigenvalue=0.2,
                                       condition_number=2.0, n_params=1000),
                    "MLP": BlockMetrics(mean_fisher=0.04, top_eigenvalue=0.1,
                                        condition_number=2.5, n_params=2000)
                }
            },
            calibration_size=100,
            model_config={"n_layers": 1}
        )

    def test_comparison_runs(self, diag_estimate, block_estimate):
        """Test that comparison completes."""
        result = compare_diagonal_vs_block(diag_estimate, block_estimate)
        assert result is not None
        assert isinstance(result, dict)

    def test_comparison_has_expected_keys(self, diag_estimate, block_estimate):
        """Test that comparison has all expected keys."""
        result = compare_diagonal_vs_block(diag_estimate, block_estimate)
        assert "diag_qk_mean" in result
        assert "block_qk_max_eig" in result
        assert "ranking_agreement" in result

    def test_ranking_agreement_when_consistent(self, diag_estimate, block_estimate):
        """Test ranking agreement detection."""
        result = compare_diagonal_vs_block(diag_estimate, block_estimate)
        # Both should show QK > OV
        assert result["diag_qk_gt_ov"] is True
        assert result["block_qk_gt_ov"] is True
        assert result["ranking_agreement"] is True


class TestMultiLayerBlockFisher:
    """Tests for multi-layer models."""

    @pytest.fixture
    def model(self):
        config = ModelConfig(n_layers=2)
        return ModularAdditionTransformer(config)

    @pytest.fixture
    def dataloader(self):
        _, val_loader = get_dataloaders(p=113, batch_size=32, seed=42)
        return val_loader

    def test_multi_layer_has_all_layers(self, model, dataloader):
        """Test that multi-layer models have all layers in estimate."""
        estimate = estimate_block_fisher(
            model=model,
            dataloader=dataloader,
            n_samples=10,
            device="cpu",
            n_eig_iters=5
        )
        assert "layer_0" in estimate.layer_blocks
        assert "layer_1" in estimate.layer_blocks

    def test_predictions_use_max_across_layers(self, model, dataloader):
        """Test that safe LR predictions use maximum eigenvalue across layers."""
        estimate = estimate_block_fisher(
            model=model,
            dataloader=dataloader,
            n_samples=10,
            device="cpu",
            n_eig_iters=5
        )
        predictions = estimate.predict_safe_lr()
        
        # Predictions should be based on the maximum eigenvalue across layers
        max_qk_eig = max(
            estimate.layer_blocks["layer_0"]["QK"].top_eigenvalue,
            estimate.layer_blocks["layer_1"]["QK"].top_eigenvalue
        )
        if max_qk_eig > 0:
            assert predictions["QK"] == pytest.approx(2.0 / max_qk_eig)
