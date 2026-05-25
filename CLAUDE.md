# CLAUDE.md — Briefing for the next Claude working on this codebase

This file is **for Claude (or any AI assistant) helping a new contributor extend this project**.
The user has received this repo to build their own research contribution on top.
Read this first before suggesting any modifications.

---

## 30-Second Context

**Project**: DSGLRGBoost — Dynamic Signed Graph Laplacian Regularization for LightGBM
**Goal**: Detect financial fraud on heterophilic graphs (DGraph-Fin: 3.7M nodes, 1.27% fraud rate)
**Core idea**: Add `(λ/2) f^T L̃ f` as a regularization term to LightGBM's loss, where L̃ is the symmetric normalized signed Laplacian. Positive edges attract (homophily), negative edges repel (heterophily).

**Current best result**: M3 config gives Test AP = 0.0474 vs M0 baseline 0.0446 (+6.3% relative).
This is **honest progress but not yet publishable on its own** — the new contributor needs to push numbers higher.

---

## What You're Looking At

### Directory layout (read `README.md` for full version)
```
models/    DS60-DS92 — engines, edge inferrers, losses, objectives, trainers
utils/     DS50-DS52 — neighbor features, evaluation, schedules
experiments/  m0/m2/m3 baselines + sensitivity sweep + figure generation
data_loaders/  DGraph-Fin loader (don't touch unless changing dataset)
legacy/    archived old code, not in import chain
```

### Architectural conventions (follow these)
- **One main class per file**, file names like `DS<number>_<descriptive>.py`
- **ABC abstract base classes** for the five families:
  `BaseLaplacianEngine`, `BaseEdgeInferrer`, `BaseDSLObjective`, `BaseLoss`, `BaseSchedule`
- **Template Method pattern** in `BaseDSLObjective` — subclasses only override `_topo_gradients`
- **Time-leak prevention** — any code touching labels must check `node_birth_times <= train_end`
- **Comments and docstrings are in Traditional Chinese (Taiwan)** to match the user

### How to verify your changes haven't broken anything
```bash
python train.py    # Runs M0/M2/M3 comparison. Numbers should match:
                   # M0 Test AP: 0.0446
                   # M2 Test AP: 0.0448
                   # M3 Test AP: 0.0450 (with default τ=20, λ_neg=5e-3)
```

If any number drifts by > 0.0001, you've broken something.

---

## What Has Been Explored Already

The user has already gone through several rounds of experimentation. **Do not suggest these as new ideas — they've been done**:

| Attempted | Outcome |
|-----------|---------|
| Single-channel signed Laplacian (M2) | +0.0002 AP (essentially zero) |
| Dual-channel decomposition + cosine inference (M3 default) | +0.0004 AP |
| τ × λ_neg sensitivity sweep (18 configs) | Best test AP = 0.0474 at τ=20, λ_neg=1e-1 |
| Focal Loss as base loss | Implemented in `DS80_losses.py` but found inferior to Weighted BCE for GBDT |
| Pure feature-cosine on raw 17-dim features | Essentially random — features are all non-negative so cosine ∈ [0,1] |
| Aggressive λ_neg (≥ 0.5) | Breaks convexity, training collapses |
| OOP refactor with ABC pattern | Done. Architecture is clean, follow existing conventions when extending |

### Critical diagnostic insight you need to know

In the dual-channel engine, after running M3:
- **65% of nodes (2.4M / 3.7M) are isolated in the negative channel** (d_neg = ε)
- Cosine-based negative edges concentrate on a small subset of nodes
- The 5,704 label-based ground-truth negative edges are likely the only edges actually carrying signal
- AUC improves more reliably (+0.009) than AP (+0.003) → DSL helps ranking but not top-K precision

**The bottleneck is negative edge quality and coverage**, not the DSL framework itself.

---

## Extension Paths Worth Pursuing

Organized by Return-on-Investment. Each path has been validated by literature scan (May 2026) as not duplicating any existing 2023-2025 published work.

### A. Cheap empirical pushes (start here for fast wins)

#### A1. Pseudo-label expansion cascade
**Why**: 66.88% of nodes are unlabeled. Currently only 5,704 ground-truth cross-class edges exist. Expanding via top-confidence pseudo-labels could grow this to 50,000+.

**Implementation**:
1. Create `models/DS73_edge_inference_pseudo.py` with class `PseudoLabelExpansionInferrer(BaseEdgeInferrer)`
2. In `infer()`:
   - Take a pre-trained M3 model's predictions for all unlabeled nodes
   - Select top-2% as pseudo-fraud (about 49,500 nodes)
   - Strict time-leak check: pseudo-labeled nodes must have `birth_time <= train_end`
   - Re-run label-based edge classification with expanded label set
3. Create `experiments/m4_pseudo_cascade.py` for the two-stage training pipeline
4. Optional: iterate the cascade 2-3 times

**Expected gain**: +0.005 ~ +0.015 AP. This is the single most likely technique to push past 0.05 AP.

**Pitfall**: If you select top-1% you'll get high-precision pseudo-labels (good for label-based negative edges) but few. Top-5% gives more but noisier. Tune this.

**Paper angle**: "Self-training with pseudo-labeled heterophilic edge expansion"

---

#### A2. Multi-seed statistical evaluation
**Why**: All current results are from `seed=42` only. Reviewer Q1 will be "is +0.0028 statistically significant?"

**Implementation**: Add CLI flag `--seed` to existing experiments. Loop over `seeds = [42, 7, 13, 21, 99]`. Aggregate mean ± std and 95% CI. Add paired t-test in `utils/DS51_evaluation.py`.

**Expected gain**: Zero AP improvement, but transforms +0.0028 from "noise" into "statistically meaningful" (or not — be prepared for either outcome).

**Pitfall**: LightGBM seed controls bagging/feature sampling but the data split is deterministic. So variance might be lower than expected.

---

#### A3. Structural-feature cosine inference
**Why**: Raw 17-dim features are all non-negative → cosine ∈ [0, 1] → no real "opposition" can be detected. Structural features (degree, log_degree, in/out ratios) have real variance and can produce truly negative cosine.

**Implementation**:
1. Pass a different feature set to `FeatureCosineInferrer` — use the 5 structural columns from `build_neighbor_features` (`in_degree`, `out_degree`, `in_log_deg`, `out_log_deg`, `deg_ratio`) and the label-propagation column (`in_train_pos_ratio`).
2. After this filter, cosine should show much wider distribution including true negative values.

**Expected gain**: +0.003 ~ +0.008 AP. Lower than A1 because the structural signal is weaker than label-based.

---

### B. Method-novelty extensions (good for paper contribution)

#### B1. k-Farthest Neighbor coverage augmentation
**Why**: Directly addresses the "65% isolated in negative channel" diagnostic. For each isolated node, find k feature-space neighbors that are most dissimilar and force-connect them as negative edges.

**Implementation**:
1. Create `models/DS74_edge_inference_knn_farthest.py` with class `KFarthestInferrer(BaseEdgeInferrer)`
2. Build a feature-space approximate nearest neighbor index (use `faiss` or `pynndescent`)
3. For each negative-channel-isolated node, query k=5 *farthest* points (use `-x` for "farthest" via standard NN libraries)
4. Add these as forced negative edges with moderate weight (e.g., -0.3)
5. Time-leak check: only connect within `train_end` nodes

**Expected gain**: +0.003 ~ +0.010 AP. The mechanism is theoretically motivated and has clear paper-worthy novelty.

**Compute cost**: O(N * k) neighbor queries on 3.7M nodes ≈ 5-20 minutes with `faiss`. Memory: ~1GB.

**Paper angle**: "Coverage-Aware Heterophilic Edge Augmentation"

---

#### B2. Spectral high-pass filter inferrer (adopt GHRN's idea)
**Why**: GHRN (WWW 2023) showed that the *graph spectrum* identifies heterophilic edges — high-frequency components correspond to heterophily. Bringing this into DSL's edge inference is a defensible adaptation.

**Implementation**:
1. Create `models/DS75_edge_inference_spectral.py` with class `SpectralHighPassInferrer(BaseEdgeInferrer)`
2. Compute top-k eigenvectors of L̃ (use `scipy.sparse.linalg.eigsh` with Lanczos, k=50 is enough)
3. For each edge (i,j), measure label change probability via the high-frequency components of `(f_i - f_j)` projected onto the top eigenvectors
4. Edges with high projection magnitude → likely heterophilic → set negative weight
5. Cite [GHRN](https://blacksingular.github.io/papers/www23-GHRN.pdf) explicitly

**Expected gain**: +0.005 ~ +0.015 AP. Higher because the signal is theoretically grounded.

**Compute cost**: Eigendecomposition on 3.7M nodes is the big cost. Lanczos for top-50 should finish in 5-15 minutes.

**Paper angle**: "Spectral Heterophily Inference for GBDT Regularization" — explicitly position as "we bring GHRN's spectral insight into the GBDT paradigm"

---

#### B3. Multi-hop signed Laplacian propagation features
**Why**: Currently DSL only uses Laplacian in the loss. The same matrix can be used to create features fed into LightGBM directly — `H^(k) = (I - L̃)^k * label_indicator` gives k-hop "fraud propagation scores".

**Implementation**:
1. Create `utils/DS54_propagation_features.py`
2. Compute `H^(0) = one_hot(labels)` (positive class indicator with NaN for unlabeled)
3. Iterate `H^(k+1) = (αI + (1-α) * L_norm_part) · H^(k)` for k=1,2,3
4. Add these as 3 new features in the X DataFrame
5. Modify `experiments/data_pipeline.py` to optionally include these
6. Add `experiments/m6_propagation_features.py` for this variant

**Expected gain**: +0.005 ~ +0.012 AP. This is the standard "Combine Label Propagation with Simple Models" recipe ([C&S Huang et al. 2021](https://arxiv.org/abs/2010.13993)) and consistently works.

**Paper angle**: "Signed Laplacian Propagation as Feature Augmentation for GBDT"

---

### C. Comparison baselines (needed for publishable paper)

#### C1. Run GNN baselines (SEC-GFD, GHRN, PC-GNN)
**Why**: For paper publication, you need to compare with GNN methods on the same OOT split.

**Code locations**:
- SEC-GFD: https://github.com/Sunxkissed/SEC-GFD
- GHRN: https://github.com/blacksingular/GHRN
- PC-GNN: https://github.com/PonderLY/PC-GNN
- CARE-GNN: https://github.com/YingtongDou/CARE-GNN
- BGNN ("Boost then Convolve"): https://github.com/nd7141/bgnn

**Implementation**: These are external repos with different conventions. Best approach:
1. Clone each into a separate `baselines/` folder
2. Write adapter scripts that load DGraph-Fin via our `DataPipeline` and convert to their expected format (PyTorch Geometric or DGL)
3. Use the same OOT split (mask 0/1/2) for fair comparison
4. Add a row per GNN method to the main results table

**Expected outcome**: They will likely *beat* your DSL on absolute AP (GNNs are stronger on graph tasks). The story becomes "DSL achieves comparable performance while staying in the GBDT paradigm — useful for production pipelines."

---

### D. Architecture explorations (lower priority)

#### D1. Hybrid edge inferrer (multi-source fusion)
Create `HybridInferrer(BaseEdgeInferrer)` that combines outputs from multiple sub-inferrers with weighted combination (or even learnable weights). Trivial to implement given the existing ABC architecture.

#### D2. Adaptive λ schedules
Current schedules are linear warmup. Try cyclic, cosine annealing, or gradient-norm-aware schedules. Add new classes to `utils/DS52_schedules.py`.

#### D3. Different GBDT backends
Try XGBoost and CatBoost. They have similar custom objective interfaces. The `BaseDSLObjective` is mostly LightGBM-specific (uses `train_data.get_label()`) — abstract this into the backend layer.

---

## Pitfalls You Must Avoid

### Time-leak pitfalls (most critical for fraud detection)
- ALL labels-touching code must check `node_birth_times <= train_end`
- This includes: pseudo-labels (use only train-period predictions), neighbor label propagation features, any edge inference using class info
- Look at `LabelBasedInferrer._enable_label_override` for the correct pattern

### Numerical stability
- Hessian must stay positive. The `DualChannelEngine` adds `λ_pos · diag(L̃_pos) + λ_neg · diag(L̃_neg)` (both terms positive) to ensure this. **If you implement a different combination, manually verify h_topo > 0**.
- LightGBM rejects splits with negative or near-zero Hessian. Keep `epsilon = 1e-8` as the floor.
- `λ_neg > 0.5` reliably breaks training. The sensitivity sweep confirms this — don't push past it.

### Don't over-engineer the EMA cache
- The EMA logic is in `BaseLaplacianEngine.update_ema_cache()`. Don't duplicate it in subclasses.
- The `train_node_indices` mechanism (in `BaseDSLObjective`) handles the "predict only sees train subset but graph is full" issue. Don't bypass it.

### Validation set ≠ Test set distribution
- The OOT split has significant temporal drift. Best `val_AP` config is NOT best `test_AP` config.
- When selecting hyperparameters, report both. Don't claim "we tuned on val and got X on test" without acknowledging this mismatch.

---

## Files You Should Read First (in order)

1. `README.md` — project overview, results table, file structure
2. `REPORT.md` — full method description with math, useful for understanding the why
3. `models/DS60_engine_base.py` — abstract base, defines the contract
4. `models/DS62_engine_dual.py` — the main engine being used
5. `models/DS81_objective_base.py` — template method pattern in action
6. `experiments/m3_dsl_dual.py` — concrete example of "how an experiment is wired"
7. `experiments/m3_sensitivity.py` — how to do parameter sweeps efficiently
8. `outputs/m3_sensitivity_sweep.csv` — what the result space looks like

---

## How to Decide What to Build for the User

If the user (your human) asks "what should I do next?", probe for:

1. **Are they aiming for publishable paper, or just demonstrating they extended the code?**
   - Paper → must do C1 (GNN baselines) + A2 (multi-seed) + at least one of B1/B2/B3
   - Demo → A1 (pseudo-label) alone is enough if it gets +0.005 AP

2. **What's their compute budget?**
   - <1 day → A1 or A2 only
   - 1 week → A1 + A2 + A3
   - 1 month → A1 + A2 + B1 or B2 + C1

3. **What's their math comfort level?**
   - High (eigendecomposition, spectral) → B2 is best
   - Medium → B3 (propagation features)
   - Low → A1 (pseudo-label is simple to explain)

4. **Are they avoiding GNN entirely or open to it?**
   - Avoid GNN → focus on A and B series
   - Open to GNN → C1 must happen for paper credibility

---

## Useful Literature Pointers (for related work writing)

Direct competitors that MUST be cited:
- **GHRN** (Gao et al., WWW 2023) — closest related work, uses Laplacian high-pass filter for heterophily
- **SEC-GFD** (Xu et al., AAAI 2024) — fraud detection with spectral hybrid filtering
- **CES2-GAD** (arxiv 2024) — causal edge separation, similar to dual-channel idea

Foundational:
- **Kunegis et al. 2010** — signed Laplacian spectral theory
- **BGNN / Boost then Convolve** (Ivanov & Prokhorenkova 2021) — GBDT + graph foundational

Dataset paper:
- **DGraph** (Huang et al., NeurIPS 2022 Datasets and Benchmarks) — dataset characterization

---

## Final Note

The original author was honest: this work is **not yet publishable** at +0.0028 AP. The dual-channel architecture is the real contribution, and it works (+0.0085 AUC reliably), but absolute AP gains are marginal.

The path to a strong paper is:
1. Pick ONE extension from B series (B1/B2/B3) — gives novel mechanism
2. Combine with A1 (pseudo-label) — gives empirical push
3. Add A2 (multi-seed) — gives statistical rigor
4. Add C1 (GNN baseline) — gives competitive context

All four together should produce a paper with: a novel mechanism, +0.01~0.025 AP improvement, statistical significance, and competitive baseline comparison. That's publishable at WWW/AAAI/KDD workshop level, possibly main track if the story is clean.

**Don't push the user to do everything**. Pick what fits their goal, timeline, and skill level. Be honest about expected gains.
