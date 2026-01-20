"""
Tests for model architecture.
"""

import pytest
import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import ModelConfig, TransformerBlock, ModularAdditionTransformer


class TestModelConfig:
    """Tests for ModelConfig."""

    def test_default_config(self):
        """Test default configuration values."""
        config = ModelConfig()
        assert config.n_layers == 1
        assert config.d_model == 128
        assert config.n_heads == 4
        assert config.d_head == 32  # 128 / 4

    def test_custom_config(self):
        """Test custom configuration."""
        config = ModelConfig(n_layers=4, d_model=256, n_heads=8)
        assert config.n_layers == 4
        assert config.d_model == 256
        assert config.d_head == 32  # 256 / 8

    def test_invalid_heads(self):
        """Test that invalid head configuration raises error."""
        with pytest.raises(AssertionError):
            ModelConfig(d_model=128, n_heads=5)  # 128 not divisible by 5


class TestTransformerBlock:
    """Tests for TransformerBlock."""

    @pytest.fixture
    def config(self):
        return ModelConfig()

    @pytest.fixture
    def block(self, config):
        return TransformerBlock(config)

    def test_forward_shape(self, block, config):
        """Test that forward pass preserves shape."""
        B, T, D = 4, 3, config.d_model
        x = torch.randn(B, T, D)
        y = block(x)
        assert y.shape == (B, T, D)

    def test_parameter_groups(self, block):
        """Test G×S parameter grouping."""
        groups = block.get_parameter_groups()

        assert "QK" in groups
        assert "OV" in groups
        assert "MLP" in groups

        # QK should have Q and K weights
        assert len(groups["QK"]) == 2
        # OV should have V and O weights
        assert len(groups["OV"]) == 2
        # MLP should have up and down weights
        assert len(groups["MLP"]) == 2


class TestModularAdditionTransformer:
    """Tests for full transformer."""

    @pytest.fixture
    def config(self):
        return ModelConfig(n_layers=2, p=113)

    @pytest.fixture
    def model(self, config):
        return ModularAdditionTransformer(config)

    def test_forward_shape(self, model, config):
        """Test forward pass output shape."""
        B, T = 8, 3
        x = torch.randint(0, config.p + 1, (B, T))
        logits = model(x)
        assert logits.shape == (B, config.p)

    def test_parameter_groups_aggregation(self, model):
        """Test that parameter groups aggregate across layers."""
        groups = model.get_parameter_groups()

        # Should have 2 layers × 2 params each = 4 QK params
        assert len(groups["QK"]) == 4
        assert len(groups["OV"]) == 4
        assert len(groups["MLP"]) == 4

        # Embed group
        assert "embed" in groups
        assert len(groups["embed"]) == 3  # embed, pos_embed, unembed

    def test_different_depths(self):
        """Test models with different depths."""
        for depth in [1, 2, 4]:
            config = ModelConfig(n_layers=depth)
            model = ModularAdditionTransformer(config)

            x = torch.randint(0, config.p + 1, (4, 3))
            logits = model(x)

            assert logits.shape == (4, config.p)
            assert len(model.blocks) == depth

    def test_gradient_flow(self, model, config):
        """Test that gradients flow through the model."""
        x = torch.randint(0, config.p + 1, (4, 3))
        y = torch.randint(0, config.p, (4,))

        logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits, y)
        loss.backward()

        # Check gradients exist for all parameters
        for name, param in model.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"
            assert not torch.isnan(param.grad).any(), f"NaN gradient for {name}"

    def test_per_layer_parameter_groups(self, model, config):
        """Test per-layer parameter grouping."""
        layer_groups = model.get_per_layer_parameter_groups()
        
        # Should have one entry per layer
        assert len(layer_groups) == config.n_layers
        
        for layer_name, groups in layer_groups.items():
            assert "layer_" in layer_name
            assert "QK" in groups
            assert "OV" in groups
            assert "MLP" in groups
            # Each layer should have 2 QK params (Q, K weights)
            assert len(groups["QK"]) == 2
            assert len(groups["OV"]) == 2
            assert len(groups["MLP"]) == 2

    def test_per_head_parameter_groups(self, model, config):
        """Test per-head parameter grouping."""
        head_groups = model.get_per_head_parameter_groups()
        
        # Should have one entry per layer
        assert len(head_groups) == config.n_layers
        
        for layer_name, layer_heads in head_groups.items():
            # Each layer should have n_heads entries
            assert len(layer_heads) == config.n_heads
            
            for head_name, head_data in layer_heads.items():
                assert "head_" in head_name
                assert "QK" in head_data
                assert "OV" in head_data
                # Each head should have 2 QK tensors and 2 OV tensors
                assert len(head_data["QK"]) == 2
                assert len(head_data["OV"]) == 2

    def test_per_layer_groups_cover_all_params(self):
        """Test that per-layer groups cover all transformer block params."""
        config = ModelConfig(n_layers=2)
        model = ModularAdditionTransformer(config)
        
        layer_groups = model.get_per_layer_parameter_groups()
        
        # Count params from layer groups
        layer_param_count = 0
        for layer_name, groups in layer_groups.items():
            for group_name, params in groups.items():
                layer_param_count += sum(p.numel() for p in params)
        
        # Count params from blocks directly (excluding LayerNorms)
        block_param_count = 0
        for block in model.blocks:
            block_param_count += block.W_Q.weight.numel()
            block_param_count += block.W_K.weight.numel()
            block_param_count += block.W_V.weight.numel()
            block_param_count += block.W_O.weight.numel()
            block_param_count += block.mlp_up.weight.numel()
            block_param_count += block.mlp_down.weight.numel()
        
        assert layer_param_count == block_param_count


class TestTransformerBlockPerHead:
    """Tests for TransformerBlock per-head methods."""

    @pytest.fixture
    def config(self):
        return ModelConfig(n_heads=4, d_model=128)

    @pytest.fixture
    def block(self, config):
        return TransformerBlock(config)

    def test_per_head_groups_structure(self, block, config):
        """Test per-head parameter group structure."""
        head_groups = block.get_per_head_parameter_groups()
        
        assert len(head_groups) == config.n_heads
        
        for h in range(config.n_heads):
            assert f"head_{h}" in head_groups
            assert "QK" in head_groups[f"head_{h}"]
            assert "OV" in head_groups[f"head_{h}"]

    def test_per_head_tensor_shapes(self, block, config):
        """Test that per-head tensors have correct shapes."""
        head_groups = block.get_per_head_parameter_groups()
        d_head = config.d_model // config.n_heads
        
        for head_name, head_data in head_groups.items():
            # Q and K slices: [d_head, d_model]
            assert head_data["QK"][0].shape == (d_head, config.d_model)
            assert head_data["QK"][1].shape == (d_head, config.d_model)
            # V slice: [d_head, d_model], O slice: [d_model, d_head]
            assert head_data["OV"][0].shape == (d_head, config.d_model)
            assert head_data["OV"][1].shape == (config.d_model, d_head)
