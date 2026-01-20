"""
Tests for data loading.
"""

import pytest
import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data import ModularAdditionDataset, get_dataloaders


class TestModularAdditionDataset:
    """Tests for ModularAdditionDataset."""

    @pytest.fixture
    def p(self):
        return 113

    def test_train_split_size(self, p):
        """Test training split has correct size."""
        train_ds = ModularAdditionDataset(p, split="train", train_frac=0.3)
        expected = int(p * p * 0.3)
        assert len(train_ds) == expected

    def test_val_split_size(self, p):
        """Test validation split has correct size."""
        val_ds = ModularAdditionDataset(p, split="val", train_frac=0.3)
        expected = p * p - int(p * p * 0.3)
        assert len(val_ds) == expected

    def test_all_split_size(self, p):
        """Test all split contains all pairs."""
        all_ds = ModularAdditionDataset(p, split="all")
        assert len(all_ds) == p * p

    def test_splits_are_disjoint(self, p):
        """Test that train and val splits don't overlap."""
        train_ds = ModularAdditionDataset(p, split="train", seed=42)
        val_ds = ModularAdditionDataset(p, split="val", seed=42)

        train_pairs = set(train_ds.pairs)
        val_pairs = set(val_ds.pairs)

        assert len(train_pairs & val_pairs) == 0

    def test_splits_cover_all(self, p):
        """Test that train + val cover all pairs."""
        train_ds = ModularAdditionDataset(p, split="train", seed=42)
        val_ds = ModularAdditionDataset(p, split="val", seed=42)

        all_pairs = set(train_ds.pairs) | set(val_ds.pairs)
        assert len(all_pairs) == p * p

    def test_modular_addition_correctness(self, p):
        """Test that targets are correct modular additions."""
        ds = ModularAdditionDataset(p, split="all")

        for i in range(min(100, len(ds))):
            x, y = ds[i]
            a, b = x[0].item(), x[1].item()
            expected = (a + b) % p
            assert y.item() == expected

    def test_input_format(self, p):
        """Test input tensor format."""
        ds = ModularAdditionDataset(p, split="train")
        x, y = ds[0]

        assert x.shape == (3,)  # [a, b, =]
        assert x[2].item() == p  # "=" token is p
        assert y.shape == ()  # scalar target

    def test_reproducibility(self, p):
        """Test that same seed gives same split."""
        ds1 = ModularAdditionDataset(p, split="train", seed=42)
        ds2 = ModularAdditionDataset(p, split="train", seed=42)

        assert ds1.pairs == ds2.pairs

    def test_different_seeds(self, p):
        """Test that different seeds give different splits."""
        ds1 = ModularAdditionDataset(p, split="train", seed=42)
        ds2 = ModularAdditionDataset(p, split="train", seed=123)

        assert ds1.pairs != ds2.pairs


class TestDataLoaders:
    """Tests for dataloader creation."""

    def test_get_dataloaders(self):
        """Test dataloader creation."""
        train_loader, val_loader = get_dataloaders(p=113, batch_size=32, seed=42)

        assert train_loader is not None
        assert val_loader is not None

    def test_batch_size(self):
        """Test that batch size is respected."""
        train_loader, _ = get_dataloaders(p=113, batch_size=64, seed=42)

        batch = next(iter(train_loader))
        x, y = batch

        assert x.shape[0] == 64
        assert y.shape[0] == 64

    def test_batch_format(self):
        """Test batch tensor format."""
        train_loader, _ = get_dataloaders(p=113, batch_size=32, seed=42)

        x, y = next(iter(train_loader))

        assert x.shape == (32, 3)
        assert y.shape == (32,)
        assert x.dtype == torch.int64
        assert y.dtype == torch.int64
