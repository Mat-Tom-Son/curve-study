"""
Transformer Models for Modular Addition
========================================

Implements a small transformer architecture with explicit G×S decomposition
for studying curvature properties of different parameter groups.

G (Geometry): QK parameters that determine attention patterns
S (Slack): OV/MLP parameters that determine value transformations
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Dict, List


@dataclass
class ModelConfig:
    """Transformer architecture configuration."""
    n_layers: int = 1
    d_model: int = 128
    n_heads: int = 4
    d_mlp: int = 512
    p: int = 113  # Modulus for addition task
    dropout: float = 0.0

    def __post_init__(self):
        assert self.d_model % self.n_heads == 0, \
            f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
        self.d_head = self.d_model // self.n_heads


class TransformerBlock(nn.Module):
    """Single transformer block with accessible QK/OV components."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # Attention components (Geometry: QK, Slack: OV)
        self.W_Q = nn.Linear(config.d_model, config.d_model, bias=False)
        self.W_K = nn.Linear(config.d_model, config.d_model, bias=False)
        self.W_V = nn.Linear(config.d_model, config.d_model, bias=False)
        self.W_O = nn.Linear(config.d_model, config.d_model, bias=False)

        # MLP components (Slack)
        self.mlp_up = nn.Linear(config.d_model, config.d_mlp, bias=False)
        self.mlp_down = nn.Linear(config.d_mlp, config.d_model, bias=False)

        # LayerNorms
        self.ln1 = nn.LayerNorm(config.d_model)
        self.ln2 = nn.LayerNorm(config.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape

        # Attention
        x_norm = self.ln1(x)
        Q = self.W_Q(x_norm).view(B, T, self.config.n_heads, self.config.d_head).transpose(1, 2)
        K = self.W_K(x_norm).view(B, T, self.config.n_heads, self.config.d_head).transpose(1, 2)
        V = self.W_V(x_norm).view(B, T, self.config.n_heads, self.config.d_head).transpose(1, 2)

        attn = (Q @ K.transpose(-2, -1)) / (self.config.d_head ** 0.5)
        attn = F.softmax(attn, dim=-1)

        out = (attn @ V).transpose(1, 2).contiguous().view(B, T, D)
        out = self.W_O(out)
        x = x + out

        # MLP
        x_norm = self.ln2(x)
        mlp_out = self.mlp_down(F.gelu(self.mlp_up(x_norm)))
        x = x + mlp_out

        return x

    def get_parameter_groups(self) -> Dict[str, List[nn.Parameter]]:
        """Return parameters grouped by G×S decomposition."""
        return {
            "QK": [self.W_Q.weight, self.W_K.weight],  # Geometry
            "OV": [self.W_V.weight, self.W_O.weight],  # Slack (attention)
            "MLP": [self.mlp_up.weight, self.mlp_down.weight]  # Slack (MLP)
        }

    def get_per_head_parameter_groups(self) -> Dict[str, Dict[str, List[torch.Tensor]]]:
        """
        Return parameters grouped by attention head for fine-grained analysis.
        
        Each head's QK and OV parameters are extracted as slices of the weight matrices.
        Note: Returns tensor slices, not nn.Parameter objects.
        
        Returns:
            Dict mapping head index (str) to {"QK": [...], "OV": [...]} tensors
        """
        d_head = self.config.d_head
        n_heads = self.config.n_heads
        
        head_groups = {}
        for h in range(n_heads):
            start = h * d_head
            end = (h + 1) * d_head
            head_groups[f"head_{h}"] = {
                "QK": [
                    self.W_Q.weight[start:end, :],
                    self.W_K.weight[start:end, :]
                ],
                "OV": [
                    self.W_V.weight[start:end, :],
                    self.W_O.weight[:, start:end]  # O projects from head dim
                ]
            }
        return head_groups


class ModularAdditionTransformer(nn.Module):
    """Transformer for modular addition task."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # Embedding (p tokens + 1 for "=" token)
        self.embed = nn.Embedding(config.p + 1, config.d_model)
        self.pos_embed = nn.Embedding(3, config.d_model)  # 3 positions: a, b, =

        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.n_layers)
        ])

        # Output head
        self.ln_final = nn.LayerNorm(config.d_model)
        self.unembed = nn.Linear(config.d_model, config.p, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)

        h = self.embed(x) + self.pos_embed(pos)

        for block in self.blocks:
            h = block(h)

        h = self.ln_final(h)
        logits = self.unembed(h[:, -1])  # Predict at "=" position

        return logits

    def get_parameter_groups(self) -> Dict[str, List[nn.Parameter]]:
        """Aggregate parameter groups across all blocks."""
        groups = {"QK": [], "OV": [], "MLP": [], "embed": [], "other": []}

        for block in self.blocks:
            block_groups = block.get_parameter_groups()
            for key in ["QK", "OV", "MLP"]:
                groups[key].extend(block_groups[key])

        groups["embed"] = [self.embed.weight, self.pos_embed.weight, self.unembed.weight]
        groups["other"] = [self.ln_final.weight, self.ln_final.bias]
        for block in self.blocks:
            groups["other"].extend([
                block.ln1.weight, block.ln1.bias,
                block.ln2.weight, block.ln2.bias
            ])

        return groups

    def get_per_layer_parameter_groups(self) -> Dict[str, Dict[str, List[nn.Parameter]]]:
        """
        Return parameters grouped by layer, then by QK/OV/MLP.
        
        Useful for layer-wise curvature analysis and block Fisher estimation.
        
        Returns:
            Dict mapping layer index (str) to {"QK": [...], "OV": [...], "MLP": [...]}
        """
        layer_groups = {}
        for idx, block in enumerate(self.blocks):
            layer_groups[f"layer_{idx}"] = block.get_parameter_groups()
        return layer_groups

    def get_per_head_parameter_groups(self) -> Dict[str, Dict[str, Dict[str, List[torch.Tensor]]]]:
        """
        Return parameters grouped by layer, then by head, then by QK/OV.
        
        Useful for head-level heterogeneity analysis per Wang et al.
        
        Returns:
            Dict mapping layer index to {head_idx: {"QK": [...], "OV": [...]}}
        """
        layer_head_groups = {}
        for idx, block in enumerate(self.blocks):
            layer_head_groups[f"layer_{idx}"] = block.get_per_head_parameter_groups()
        return layer_head_groups

