# Pre-Registration: Post-Hoc Curvature Estimation as a Predictor of Model Modification Safety

## Study Information

### Title
**Curvature Without Trajectory: Can Post-Hoc Fisher Information Predict Fine-Tuning Stability in Transformers?**

### Authors
Mat [Last Name]
[Affiliation]

### Description
This study investigates whether local curvature information, estimated post-hoc from model weights alone, can predict catastrophic failures during fine-tuning when optimizer state is unavailable. We build on recent findings that trained neural networks admit two levels of description: Level 1 (weights, determining inference) and Level 2 (modification semantics, determining which operations preserve coherent function). Prior work demonstrated that resetting optimizer state while preserving weights can cause catastrophic collapse in deep transformers, suggesting that modification safety depends on trajectory information not encoded in the checkpoint.

The optimizer state (Adam's momentum and variance estimates) approximates local curvature along the training trajectory. We hypothesize that this curvature information can be recovered post-hoc via Fisher Information estimation on a calibration dataset, enabling prediction of safe learning rate bounds without access to training history.

If successful, this work would provide a practical method for pre-modification safety audits and inform standards for what metadata should accompany model checkpoints intended for fine-tuning.

### Research Questions
1. Can diagonal Fisher Information estimated post-hoc predict which learning rates will cause training instability after optimizer state reset?
2. Does the predictive validity of Fisher estimates vary by parameter group (QK vs. OV/MLP circuits)?
3. At what model depth does post-hoc curvature estimation become insufficient for predicting modification safety?

---

## Hypotheses

### Primary Hypotheses

**H1 (Curvature-Stability Correspondence):** There exists a monotonic relationship between Fisher-estimated curvature and the maximum safe learning rate for fine-tuning after optimizer reset.

*Operationalization:* For each parameter group, we will compute the diagonal Fisher Information F_ii and the empirically determined maximum learning rate η_max that maintains >95% of baseline accuracy over 100 fine-tuning steps. We predict a negative correlation: higher curvature → lower safe learning rate.

*Directional prediction:* Pearson r < -0.5 between log(F_ii) and log(η_max) across parameter groups.

**H2 (G×S Differentiation):** Fisher-estimated curvature will be systematically higher for QK (Geometry) parameters than for OV/MLP (Slack) parameters in converged models.

*Operationalization:* We will compare mean diagonal Fisher values between QK and OV/MLP parameter groups.

*Directional prediction:* Mean F_ii(QK) > Mean F_ii(OV/MLP) with Cohen's d > 0.8.

**H3 (Depth-Dependent Validity):** The predictive validity of post-hoc Fisher estimates will decrease with model depth.

*Operationalization:* We will measure prediction accuracy (whether Fisher-derived learning rate bounds prevent collapse) at 1, 2, and 4 layers.

*Directional prediction:* Prediction accuracy will be highest at 1 layer and lowest at 4 layers.

### Secondary Hypotheses

**H4 (Calibration Set Size):** Fisher estimates computed on larger calibration sets will have higher predictive validity.

**H5 (Training Phase Sensitivity):** Fisher estimates from models checkpointed at different training phases (pre-grokking, post-grokking) will show qualitatively different curvature profiles, with post-grokking models showing sharper QK curvature.

---

## Design Plan

### Study Type
Computational experiment with trained neural networks.

### Blinding
Not applicable (computational study). However, learning rate sweep experiments will be conducted before examining Fisher estimates to prevent post-hoc threshold selection.

### Study Design
We employ a 3 × 3 × 5 factorial design:
- **Model depth:** 1, 2, 4 transformer layers
- **Calibration set size:** 100, 500, 1000 samples
- **Random seeds:** 5 independent training runs per condition

For each trained model, we will:
1. Train to convergence on modular addition (a + b mod 113)
2. Compute diagonal Fisher Information on held-out calibration set
3. Conduct learning rate sweeps with optimizer state reset
4. Compare Fisher-predicted safe learning rates to empirically determined safe learning rates

### Randomization
- Training data splits randomized per seed
- Calibration samples randomly selected from held-out validation set
- Learning rate sweep order randomized to prevent ordering effects

---

## Sampling Plan

### Existing Data
No existing data. All models will be trained from scratch for this study.

### Data Collection Procedures

**Model Training:**
- Architecture: Transformer with 128 dimensions, 4 attention heads per layer, 512-dimensional MLP
- Task: Modular addition (a + b mod 113)
- Training: AdamW optimizer, weight decay 1.0, learning rate 1e-3
- Convergence criterion: >99% validation accuracy sustained for 1000 steps
- Training will continue until grokking is observed (sudden generalization after extended memorization phase)

**Fisher Information Estimation:**
- Computed as diagonal of empirical Fisher: F_ii = E[(∂L/∂θ_i)²]
- Estimated over calibration set using single backward passes
- Separate estimates for QK parameters and OV/MLP parameters

**Learning Rate Sweep:**
- Learning rates: [1e-1, 5e-2, 1e-2, 5e-3, 1e-3, 5e-4, 1e-4, 5e-5, 1e-5]
- 100 fine-tuning steps per learning rate
- Optimizer state reset before each sweep condition
- Accuracy measured every 10 steps

### Sample Size
- 5 seeds × 3 depths = 15 trained models
- 3 calibration set sizes × 15 models = 45 Fisher estimation conditions
- 9 learning rates × 45 conditions = 405 fine-tuning experiments

### Sample Size Rationale
Based on pilot observations, the collapse/stability distinction is typically unambiguous (accuracy drops to <60% vs. maintains >95%). With 5 seeds per condition, we have 80% power to detect effect sizes of d > 1.2 at α = 0.05, which is smaller than the observed effect in prior work (complete collapse vs. stability).

### Stopping Rule
Data collection will continue until all 405 fine-tuning experiments are complete. No early stopping based on results.

---

## Variables

### Manipulated Variables

1. **Model Depth** (between-subjects)
   - 1 layer, 2 layers, 4 layers
   
2. **Calibration Set Size** (within-subjects)
   - 100, 500, 1000 samples from validation distribution
   
3. **Fine-Tuning Learning Rate** (within-subjects)
   - 9 values logarithmically spaced from 1e-5 to 1e-1

### Measured Variables

1. **Diagonal Fisher Information** (continuous)
   - Per-parameter curvature estimate
   - Aggregated by parameter group (QK, OV, MLP)
   
2. **Fine-Tuning Stability** (binary)
   - Stable: accuracy remains >95% of baseline throughout 100 steps
   - Collapse: accuracy drops below 60% at any point
   
3. **Maximum Safe Learning Rate** (continuous)
   - Highest learning rate that maintains stability
   
4. **Accuracy Trajectory** (time series)
   - Validation accuracy at steps 0, 10, 20, ..., 100

### Indices

1. **Fisher-Predicted Safe Learning Rate**
   - η_predicted = 2 / max(F_ii) for each parameter group
   - Based on standard stability bound for gradient descent
   
2. **Prediction Accuracy**
   - Proportion of learning rates correctly classified as safe/unsafe by Fisher prediction
   
3. **G×S Curvature Ratio**
   - Mean F_ii(QK) / Mean F_ii(OV/MLP)

---

## Analysis Plan

### Statistical Models

**H1 Analysis:**
- Pearson correlation between log(mean Fisher curvature) and log(maximum safe learning rate) across all models and parameter groups
- Mixed-effects regression with maximum safe learning rate as outcome, Fisher curvature as predictor, and random intercepts for seed and depth

**H2 Analysis:**
- Paired t-test comparing mean Fisher values for QK vs. OV/MLP within each model
- Effect size: Cohen's d with 95% CI

**H3 Analysis:**
- Logistic regression predicting collapse (binary) from Fisher-predicted safety and depth
- Interaction term: Fisher prediction × Depth
- If interaction is significant and negative, predictive validity decreases with depth

**Exploratory Analysis:**
- ROC curves for Fisher-based collapse prediction at each depth
- Visualization of curvature profiles across training (for H5)
- Comparison of diagonal Fisher to full Fisher (low-rank approximation) on subset of models

### Transformations
- Fisher values will be log-transformed before analysis (expected to span several orders of magnitude)
- Learning rates will be log-transformed

### Inference Criteria
- α = 0.05 for all confirmatory tests
- Bonferroni correction for multiple primary hypotheses (adjusted α = 0.017)
- Effect sizes reported with 95% confidence intervals

### Data Exclusion
- Models that fail to achieve >99% validation accuracy will be excluded and rerun with different seed
- Fine-tuning runs with NaN losses will be recorded as "collapse" at the step where NaN first occurred

### Missing Data
Not applicable (computational study—all data will be generated).

### Exploratory Analysis
We will conduct the following exploratory analyses, clearly labeled as exploratory:

1. **Layer-wise Fisher profiles:** Do certain layers show higher curvature than others?
2. **Curvature evolution during training:** How do Fisher estimates change if computed at different checkpoints during training?
3. **Comparison to optimizer state:** For models where we retain optimizer state, how well does Adam's second moment correlate with post-hoc Fisher estimates?
4. **Alternative curvature estimators:** How do diagonal Fisher, K-FAC, and Hessian-vector products compare as predictors?

---

## Other

### Ethics
This study involves only computational experiments with neural networks trained on synthetic mathematical tasks. No human subjects, no personal data, no potential for dual use.

### Constraints on Generality
Results will be obtained on small transformers (1-4 layers) trained on modular addition. Generalization to:
- Larger models (billions of parameters)
- Language modeling tasks
- Other architectures (CNNs, SSMs)
- Other optimizers (SGD, LAMB)

...remains an open question requiring future work.

### Code and Data Availability
All code will be released publicly upon completion. Trained model checkpoints, Fisher estimates, and fine-tuning trajectories will be archived on Zenodo with DOI assignment.

Repository structure:
```
/code
  /training        - Model training scripts
  /fisher          - Fisher Information estimation
  /finetuning      - Learning rate sweep experiments
  /analysis        - Statistical analysis notebooks
/data
  /checkpoints     - Trained model weights
  /fisher_estimates - Computed Fisher values
  /trajectories    - Fine-tuning accuracy logs
/results
  /figures         - Generated plots
  /tables          - Summary statistics
```

### Timeline
- Model training: 1 week
- Fisher estimation: 2 days
- Fine-tuning experiments: 1 week
- Analysis and write-up: 1 week

### Anticipated Results and Interpretation

**If H1 confirmed:** Post-hoc curvature estimation is viable for predicting modification safety. This suggests a practical path toward checkpoint metadata standards.

**If H1 disconfirmed:** The optimizer state encodes information beyond simple curvature—possibly trajectory-specific information about the direction of safe steps, not just their magnitude. This would suggest that Level 2 information is fundamentally non-recoverable from endpoints alone.

**If H2 confirmed:** The G×S decomposition has a measurable curvature signature, providing a concrete operationalization for identifying fragile vs. flexible parameters.

**If H3 confirmed:** Depth creates additional modification constraints beyond what local curvature captures, consistent with metastability findings. This would suggest that curvature metadata is necessary but not sufficient at scale.

---

## References

Achille, A., Rovere, M., & Soatto, S. (2019). Critical learning periods in deep networks. ICLR.

Elhage, N., Nanda, N., Olsson, C., et al. (2021). A mathematical framework for transformer circuits. Transformer Circuits Thread.

Nanda, N., Chan, L., Lieberum, T., Smith, J., & Steinhardt, J. (2023). Progress measures for grokking via mechanistic interpretability. ICLR.

Peng, S., Chen, P.-Y., Hull, M., & Chau, D. H. (2024). Navigating the safety landscape: Measuring risks in finetuning large language models. NeurIPS.

[Author]. (2026). Two levels of learned structure: Why checkpoints are not complete artifacts. [Current manuscript].

---

## Declaration

I confirm that this pre-registration accurately describes the planned study. Any deviations from this plan will be documented and disclosed in the final manuscript.

Date: [To be filled upon registration]
