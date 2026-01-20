# Enhancement Scoping: Literature-Informed Refinements

Based on the literature review, here's a concrete breakdown of what each enhancement requires.

---

## Summary: Effort Estimates

| Priority | Enhancement | New Files | Modified Files | Est. Effort | Value |
|----------|-------------|-----------|----------------|-------------|-------|
| 🔴 HIGH | Block-diagonal Fisher | 1 | 2 | 4-6 hours | Critical validation |
| 🔴 HIGH | Training trajectory logging | 0 | 2 | 2-3 hours | Unlocks dynamic analysis |
| 🔴 HIGH | Refined instability metrics | 0 | 2 | 2-3 hours | Better science |
| 🟡 MED | Extended geometric metrics | 1 | 2 | 3-4 hours | Robustness |
| 🟡 MED | Per-layer/head H2 analysis | 0 | 2 | 2-3 hours | Heterogeneity story |
| 🟡 MED | Safety basin testing | 0 | 2 | 2-3 hours | Novel contribution |
| 🟢 LOW | Cross-validation strategy | 0 | 1 | 1-2 hours | Confidence boost |
| 🟢 LOW | Mid-training checkpoint test | 0 | 1 | 1-2 hours | Neat result |

**Total: ~18-26 hours of implementation** (can be done incrementally)

---

## 🔴 HIGH PRIORITY

### 1. Block-Diagonal Fisher Comparison

**Why**: Diagonal Fisher misses parameter co-adaptations. Block-diagonal validates whether your findings are real or artifacts.

**Implementation**:

```
NEW: src/fisher_block.py
├── BlockFisherEstimate dataclass
├── estimate_block_fisher() - layer-wise blocks
├── compare_diagonal_vs_block() - validation function
└── block_predict_safe_lr() - using block eigenvalues

MODIFY: src/fisher.py
├── Add get_layer_parameter_groups() to models.py
└── Return both diagonal and block estimates

MODIFY: scripts/02_compute_fisher.py
├── Compute both diagonal and block Fisher
└── Log comparison metrics
```

**Algorithm** (layer-wise block Fisher):
```python
def estimate_block_fisher(model, dataloader, n_samples):
    """Compute block-diagonal Fisher per layer."""
    blocks = {}
    for layer_idx, layer in enumerate(model.blocks):
        # Get all params in this layer
        layer_params = list(layer.parameters())
        n_params = sum(p.numel() for p in layer_params)
        
        # Accumulate outer products: E[gg^T] for layer
        block = torch.zeros(n_params, n_params)
        for x, y in dataloader:
            grads = get_layer_gradients(model, layer, x, y)
            g = torch.cat([g.flatten() for g in grads])
            block += torch.outer(g, g)
        
        blocks[f"layer_{layer_idx}"] = block / n_samples
    
    return blocks  # Can compute eigenvalues for stability bounds
```

**Outputs**: 
- Block eigenvalues per layer
- Comparison: does diagonal QK > OV hold when using block Fisher?
- Condition numbers per layer

**Effort**: 4-6 hours

---

### 2. Training Trajectory Logging

**Why**: Curvature *dynamics* during grokking are the story. Static endpoint analysis misses the transition.

**Implementation**:

```
MODIFY: src/training.py
├── Add TrajectoryMetrics dataclass
├── Compute every N steps during training:
│   ├── Diagonal Fisher (sampled, fast)
│   ├── Weight norms by parameter group (QK/OV/MLP)
│   ├── Top Hessian eigenvalue (power iteration, ~10 iters)
│   └── Loss landscape sharpness estimate
└── Save trajectory to checkpoint

MODIFY: src/analysis.py  
├── plot_curvature_trajectory()
├── detect_grokking_point() - from curvature inflection
└── correlate_trajectory_with_stability()
```

**Fast curvature sampling** (every 500 steps):
```python
def sample_curvature_metrics(model, loader, device, n_samples=50):
    """Fast curvature snapshot for trajectory logging."""
    # 1. Diagonal Fisher (already have this, just sample fewer)
    fisher_sample = estimate_fisher(model, loader, n_samples, device)
    
    # 2. Weight norms by group
    groups = model.get_parameter_groups()
    norms = {g: sum(p.norm().item()**2 for p in ps)**0.5 
             for g, ps in groups.items()}
    
    # 3. Top eigenvalue via power iteration (10 iterations)
    top_eig = power_iteration_top_eigenvalue(model, loader, n_iters=10)
    
    return {
        "fisher_qk_mean": fisher_sample.diagonal["QK"].mean().item(),
        "fisher_ov_mean": fisher_sample.diagonal["OV"].mean().item(),
        "weight_norm_qk": norms["QK"],
        "weight_norm_ov": norms["OV"],
        "top_eigenvalue": top_eig,
        "step": current_step
    }
```

**New plots**:
- Curvature vs. step (shows grokking transition)
- QK/OV ratio evolution
- Weight norm collapse at generalization

**Effort**: 2-3 hours

---

### 3. Refined Instability Metrics (Edge of Stability)

**Why**: Networks don't simply fail above a threshold - they oscillate near 2/η. Binary stable/unstable is too coarse.

**Implementation**:

```
MODIFY: src/finetuning.py
├── Track per-step loss (not just every 10 steps)
├── Compute loss oscillation amplitude
├── Detect oscillatory vs. divergent failure modes
├── Find critical LR (knee in stability curve)
└── Add sharpness tracking during sweep

MODIFY: SweepResult dataclass
├── Add oscillation_amplitude: float
├── Add failure_mode: Literal["stable", "oscillatory", "divergent"]
├── Add loss_trajectory: List[float]  # full trajectory
└── Add sharpness_at_failure: Optional[float]
```

**Refined metrics**:
```python
def classify_instability(loss_trajectory, threshold=0.6):
    """Classify failure mode per Edge of Stability literature."""
    final_loss = loss_trajectory[-1]
    max_loss = max(loss_trajectory)
    
    # Oscillation = std of last 20% of trajectory
    tail = loss_trajectory[int(len(loss_trajectory) * 0.8):]
    oscillation = np.std(tail)
    
    if final_loss < threshold:
        return "stable", oscillation
    elif max_loss > 10 * loss_trajectory[0]:  # Diverged
        return "divergent", oscillation
    else:
        return "oscillatory", oscillation  # EoS regime
```

**New analysis**:
- Correlate Fisher with *critical LR* (continuous), not binary stable/unstable
- Separate oscillatory failures from true divergence
- Test if Fisher predicts the 2/η boundary

**Effort**: 2-3 hours

---

## 🟡 MEDIUM PRIORITY

### 4. Extended Geometric Metrics

**New file**: `src/geometry.py`

```python
# Metrics to add:
def compute_hessian_trace(model, loader, n_samples):
    """Sum of diagonal Hessian = total curvature."""
    
def power_iteration_top_eigenvalue(model, loader, n_iters=20):
    """Largest Hessian eigenvalue via Hv products."""
    
def estimate_condition_number(model, loader):
    """Ratio of max to min non-zero eigenvalue."""
    
def compute_hessian_rank(model, loader, threshold=1e-6):
    """Approximate rank via singular value decay."""
```

**Integration**: Add to trajectory logging and final analysis.

**Value**: Multiple lenses on curvature story; robustness if diagonal Fisher is noisy.

**Effort**: 3-4 hours

---

### 5. Per-Layer/Head H2 Validation

**Why**: Wang et al. found head heterogeneity. Global QK > OV might hide per-head variation.

**Implementation**:

```
MODIFY: src/models.py
├── get_per_head_parameter_groups()
└── get_per_layer_parameter_groups()

MODIFY: src/analysis.py
├── compute_gs_ratio_by_layer()
├── compute_gs_ratio_by_head()
├── plot_layer_heterogeneity()
└── test: Does G×S explain more variance than layer-wise splits?
```

**New outputs**:
- Effect sizes by layer (Table: Layer 1 QK/OV = X, Layer 2 = Y, ...)
- Effect sizes by head
- Visualization: Fisher heatmap (layers × heads × QK/OV)

**Effort**: 2-3 hours

---

### 6. Safety Basin Testing

**Why**: Peng et al. showed flat basin + sharp cliffs. Test if Fisher predicts proximity to cliff.

**Implementation**:

```
MODIFY: src/finetuning.py
├── Track weight drift from initialization: ||w - w_0||
├── Measure loss jump magnitude when failure occurs
└── Correlate Fisher with (distance at failure, loss jump)

NEW analysis:
├── Does high Fisher → small drift before failure?
├── Plot: weight drift vs. learning rate at failure point
└── Interpret: Fisher as "distance to basin boundary"
```

**Effort**: 2-3 hours

---

## 🟢 LOW PRIORITY

### 7. Cross-Validation Strategy

**Simple addition** to experiment config:

```yaml
experiment:
  train_seeds: [0, 1, 2, 3]
  validation_seeds: [4]  # Hold out for generalization test
```

Modify `04_analyze_results.py` to report:
- Train accuracy (seeds 0-3)
- Held-out accuracy (seed 4)
- Generalization gap

**Effort**: 1-2 hours

---

### 8. Mid-Training Checkpoint Test

**Novel experiment**: Does endpoint curvature predict mid-training instability?

```python
# In 01_train_models.py:
- Save checkpoint at step 5000 (pre-grokking, memorization phase)
- Save checkpoint at convergence (post-grokking)

# New script: scripts/05_test_transfer.py
- Compute Fisher on final model
- Use it to predict safe LRs for mid-training checkpoint
- Run sweeps on mid-training checkpoint
- Measure: Does final Fisher predict mid-training stability?
```

**Value**: Tests whether endpoint curvature carries signal about earlier training phases.

**Effort**: 1-2 hours

---

## Recommended Implementation Order

### Phase 1: Core Refinements (Day 1)
1. ✅ Training trajectory logging (2-3h)
2. ✅ Refined instability metrics (2-3h)

### Phase 2: Fisher Validation (Day 2)  
3. ✅ Block-diagonal Fisher (4-6h)
4. ✅ Per-layer/head H2 analysis (2-3h)

### Phase 3: Extended Geometry (Day 3)
5. ✅ Extended geometric metrics (3-4h)
6. ✅ Safety basin testing (2-3h)

### Phase 4: Polish (Optional)
7. Cross-validation strategy (1-2h)
8. Mid-training checkpoint test (1-2h)

---

## What This Enables

After these enhancements, you can answer:

1. **Is diagonal Fisher reliable?** → Block comparison validates
2. **When does curvature matter?** → Trajectory shows grokking dynamics  
3. **What is "instability"?** → EoS lens distinguishes oscillatory from divergent
4. **Is QK > OV universal?** → Per-layer/head analysis shows heterogeneity
5. **What does Fisher predict?** → Basin distance, not just binary failure

---

## Files Changed Summary

```
NEW FILES:
├── src/fisher_block.py      # Block-diagonal Fisher
├── src/geometry.py          # Extended geometric metrics
└── scripts/05_test_transfer.py  # Mid-training transfer test

MODIFIED FILES:
├── src/models.py            # Per-layer/head parameter groups
├── src/training.py          # Trajectory logging
├── src/fisher.py            # Integration with block Fisher
├── src/finetuning.py        # Refined instability metrics, basin testing
├── src/analysis.py          # New plots, per-layer H2, trajectory analysis
├── config/experiment.yaml   # New config options
└── run_all.py               # Integrate new stages
```

---

## Questions for You

1. **Which phase do you want to tackle first?** I'd recommend Phase 1 (trajectory + instability refinements) since it's quick and immediately improves your science.

2. **Block Fisher scope**: Full block-diagonal per layer, or simpler layer-wise scalar summaries?

3. **Hessian eigenvalue computation**: Power iteration is fast but approximate. Want exact (slower, via `torch.linalg.eigh`) or approximate?

4. **Config preference**: Add new YAML sections, or keep current structure with optional flags?
