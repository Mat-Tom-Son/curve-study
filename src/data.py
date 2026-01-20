"""
Modular Addition Dataset
========================

Dataset for the modular addition task: (a, b) -> (a + b) mod p

This is the standard grokking benchmark task that exhibits a sharp
generalization transition after extended memorization.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple


class ModularAdditionDataset(Dataset):
    """Dataset for modular addition: (a, b) -> (a + b) mod p"""

    def __init__(
        self,
        p: int,
        split: str = "train",
        train_frac: float = 0.3,
        seed: int = 42
    ):
        """
        Initialize the dataset.

        Args:
            p: The modulus for addition
            split: One of "train", "val", or "all"
            train_frac: Fraction of pairs to use for training
            seed: Random seed for reproducible splits
        """
        self.p = p

        # Generate all pairs
        all_pairs = [(a, b) for a in range(p) for b in range(p)]

        # Deterministic split
        rng = torch.Generator().manual_seed(seed)
        perm = torch.randperm(len(all_pairs), generator=rng).tolist()

        n_train = int(len(all_pairs) * train_frac)

        if split == "train":
            self.pairs = [all_pairs[i] for i in perm[:n_train]]
        elif split == "val":
            self.pairs = [all_pairs[i] for i in perm[n_train:]]
        elif split == "all":
            self.pairs = all_pairs
        else:
            raise ValueError(f"Unknown split: {split}. Must be 'train', 'val', or 'all'")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        a, b = self.pairs[idx]
        target = (a + b) % self.p
        # Input: [a, b, =] as token indices
        # We use a, b directly and add p as the "=" token
        return torch.tensor([a, b, self.p]), torch.tensor(target)


def get_dataloaders(
    p: int,
    batch_size: int,
    seed: int = 42,
    train_frac: float = 0.3
) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and validation dataloaders.

    Args:
        p: Modulus for addition
        batch_size: Batch size for dataloaders
        seed: Random seed for splits and shuffling
        train_frac: Fraction of data for training

    Returns:
        Tuple of (train_loader, val_loader)
    """
    train_ds = ModularAdditionDataset(p, "train", train_frac=train_frac, seed=seed)
    val_ds = ModularAdditionDataset(p, "val", train_frac=train_frac, seed=seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed)
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, val_loader
