# FISSURE (v0.7.0)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF%20(v0.1.0%20preprint)-b31b1b.svg)](paper/FISSURE.pdf) [![Method](https://img.shields.io/badge/Method-v0.7.0%20derivation-2f5597.svg)](METHOD.md)

**Zero-Tuning Multiscale Statistical-Flow Hierarchical Clustering for Single-Cell and High-Dimensional Data**

https://github.com/user-attachments/assets/eb591444-1c54-4f03-8ede-07876bb745b8

*FISSURE v0.1.0 — Twenty-five in a crowd (4:49 explainer; [full 1080p60 master MP4](https://github.com/openevidence/fissure/releases/download/v0.4.1/FISSURE_explainer_1080p60.mp4)). Recorded on v0.1.0; v0.7.0 replaces those early heuristics with the unified diffusion-memory law in [`METHOD.md`](METHOD.md).*

FISSURE is a zero-tuning-knob replacement for Leiden and Louvain clustering. Instead of optimizing modularity at an arbitrary resolution, it compares how easily probability mass crosses a boundary against how long diffusion takes to forget which side a point came from, using one dimensionless equation at every scale.

## Why FISSURE?

- **Calibrated on unimodal and curved nulls.** Leiden, Louvain and PhenoGraph split the 6 standard 10k–15k Gaussian, Student-t₄ and curved-manifold nulls into 7–53 clusters; FISSURE returns K = 1 on all 6 plus the 1M Gaussian null.
- **Resolves rare cell types without shattering large ones.** On `rare_extreme_50k` it keeps 100% of the 50k bulk intact while recovering all 5 rare groups (ARI 0.987, rare F1 0.982), and on real mouse trachea it finds the 26 rare ionocytes (F1 0.762) across 30/30 subsampled refits.
- **Exact determinism and parity.** Results are bit-identical across repeated runs, random row permutations, and CPU vs. CUDA GPU (1.0000 ARI parity on all 18 benchmarks).
- **Scales to 10M+ cells in 0.2 GB VRAM.** Online `predict()` maps new cells at 120k–153k cells/s with out-of-distribution novelty scores and zero drift to fitted labels.

## How it works

1. **Canonical empirical support.** Rows are translated, scaled by a single global spread, ordered canonically, and compressed to at most 65,536 deterministic quadrature sites above capacity while keeping exact observation counts.
2. **Connected boundary proposals.** One-step Markov stability (smart local moving + spectral sweeps) followed by conditional information refinement proposes candidate boundaries without deciding which populations exist.
3. **One unified merge law.** Adjacent blocks merge whenever diffusion across the cut is fast relative to the pair's mixing time and profile support (see [`METHOD.md`](METHOD.md)):

$$
3 \, J \, R \, P^2 \, B \;\ge\; M
$$

4. **Hierarchy and online transfer.** Fitted leaves are ordered into a SciPy-compatible `linkage_` tree for `cut(k)`, and `predict()` / `predict_proba()` score unseen queries via closed-neighborhood Shepard interpolation.

### What's new in v0.7.0

- **Single-equation diffusion-memory redesign:** Replaces the 50/50 split valley test with the unified law in [`METHOD.md`](METHOD.md), lifting 9-dataset GPU mean ARI from 0.381 (v0.6.0) to 0.504 while beating oracle Leiden sweeps on 6 of 9 real datasets.
- **Rare-population breakthrough:** Recovers all 5 rare satellites on `rare_extreme_50k` (ARI 0.000 → 0.987, rare F1 0.982), PBMC3k megakaryocytes (rF1 0.043 → 0.929), lung ionocytes (rF1 0.026 → 0.804), trachea ionocytes (0.000 → 0.762, 30/30 refits), and 1M/10M 0.05% rare atlases (8/8 seeds at 1M in 5.89 s and 0.20 GB VRAM; 10M in 29.59 s).
- **Null hardening:** Uses each pair's merged scatter for chart persistence (trajectories 190/192 and 46/48), weights quotient witnesses by 1-step retention (8/8 tested skewed/heavy-tailed sets K = 1), and drops the compression proposal term (Student-t₃ 200k × 50 K = 1).
- **Faster CPU, sparse input and exact parity:** Accepts `scipy.sparse` directly, speeds up CPU on 17 of 18 benchmarks vs. v0.6.0 (0.20× on Swiss roll 0.64 → 3.19 s up to 14.0×; faster than default Leiden on 6 of 9 real sets on CPU and 8 of 9 on GPU), and hits 1.0000 CPU/GPU parity on all 18.
- **Tradeoffs vs. v0.6.0:** GPU runtime is slower on 11 of 18 small/medium sets (MNIST 5.17 → 10.47 s), `predict()` runs at 120k–153k vs. 403k–544k cells/s, and retention weighting can merge low-separation (~4 sd) multi-group mixtures.

## Installation

```bash
pip install fissure-cluster            # CPU (NumPy + SciPy + Numba)
pip install "fissure-cluster[gpu]"     # + PyTorch CUDA acceleration
pip install "fissure-cluster[anndata]" # + Scanpy / AnnData drop-in wrapper
```

## Quick start

```python
from fissure import Fissure

model = Fissure().fit(X)              # X: (N, D) dense or scipy.sparse matrix
labels = model.labels_                # Fitted leaf clusters (0 .. K-1)
coarse = model.cut(n_clusters=5)      # Exact 5-cluster cut of linkage_

probs, novelty = model.predict_proba(X_new)
pred = model.predict(X_new)
pred_coarse = model.predict(X_new, n_clusters=5)
```

Scanpy / AnnData drop-in:

```python
import fissure

fissure.tl.fissure(adata)                      # Uses adata.obsm["X_pca"] automatically
adata.write_h5ad("clustered.h5ad")             # Strictly HDF5-serializable metadata
fissure.tl.predict(adata_query, adata)         # Works before or after save/reload
```

## Benchmarks (zero tuning, warmed H100 GPU and CPU)

Numbers below come verbatim from [`benchmarks/final_scorecard.json`](benchmarks/final_scorecard.json) and [`benchmarks/baselines_dev.json`](benchmarks/baselines_dev.json). CPU and GPU labels agree with 1.0000 ARI parity on all 18 benchmarks; times are shown as `(GPU / CPU)`.

![Null calibration, rare-group recovery and scaling](figures/fig1_null_and_resolution_limit.png)

### Null calibration (ground truth K = 1)

| Dataset | **FISSURE v0.7.0** (GPU / CPU) | Leiden (1.0) | Louvain | PhenoGraph | HDBSCAN |
|---|---:|---:|---:|---:|---:|
| Isotropic 50D Gaussian (10k) | **1** (1.03s / 1.07s) | 36 | 33 | 16 | 0 (100% noise) |
| Anisotropic 50D Gaussian (10k) | **1** (0.63s / 0.70s) | 10 | 8 | 9 | 0 (100% noise) |
| Heavy-tailed Student-t₄ 50D (10k) | **1** (0.63s / 0.69s) | 9 | 9 | 7 | 0 (100% noise) |
| 3D Swiss roll (15k) | **1** (3.53s / 3.19s) | 53 | 52 | 37 | 2 (8% noise) |
| Smooth trajectory (10k) | **1** (0.50s / 0.60s) | 10 | 10 | 10 | 3 (97% noise) |
| Curved uniform sheet (10k) | **1** (0.63s / 0.71s) | 12 | 10 | 12 | 4 (97% noise) |
| 1M-cell 32D Gaussian (1M) | **1** (11.18s, 0.20 GB) | — | — | — | — |

Extended multi-seed null checks:

- Smooth density-gradient trajectories (uniform, exp, half-normal, beta): 190/192 K = 1; steep beta trajectory: 46/48 K = 1
- Closed 10D ring (N = 2k): 20/20 K = 1; 5D Cauchy (N = 2k): 20/20 K = 1; 2D banana (N = 3k): 20/20 K = 1
- Tested skewed and heavy-tailed axes (10k–200k): Laplace 60k / 200k (d = 10), Gamma(0.5) 10k × 30, Gamma(1) 40k × 32, Gamma(2) 200k × 50, LogNormal(0.5 / 1.0), and Student-t₃ 200k × 50 all return K = 1 (more extreme skewed axes such as Gamma(0.3), Gamma(0.5) at 200k × 50, or Weibull(0.7) at 200k × 50 can still split)

### Resolution limit and 3-level hierarchy

| Benchmark | Metric | **FISSURE v0.7.0** (GPU / CPU) | Leiden (res=1.0) | Leiden (res=0.2) | Louvain | HDBSCAN |
|---|---|---:|---:|---:|---:|---:|
| `rare_extreme_50k` (50k giant + five 0.05%–0.2% rare) | K / ARI / rare F1 / giant intact | **K=6, ARI 0.987, rF1 0.982, 100%** (4.74s / 5.45s) | K=11, ARI 0.006, rF1 0.939, 24% | K=6, ARI 0.990, rF1 0.986, 100% | K=13, ARI 0.004 | K=2, ARI -0.001 (71% noise) |
| `multiscale_imbalanced_40k` (200× imbalance, 3 levels) | Leaf / Mid / Super ARI | **1.000 / 1.000 / 1.000** (K=26, 1.88s / 2.38s) | 1.000 (flat) | 1.000 (flat) | 1.000 (flat) | 1.000 (0% noise) |
| `hierarchical_tree_30k` (3 → 12 → 60 nested) | Leaf / Mid / Super ARI | **1.000 / 1.000 / 1.000** (K=60, 1.36s / 1.63s) | 1.000 (flat) | 1.000 (flat) | 1.000 (flat) | 1.000 (0% noise) |

### Real high-dimensional and single-cell atlases

![Real and single-cell benchmarks and runtime scaling](figures/fig2_benchmarks_and_blind_eval.png)

| Dataset (N, true K) | **FISSURE v0.7.0** (GPU / CPU) | Leiden (res=1.0) | Leiden sweep (0.2–5.0) ARI | Louvain | PhenoGraph | HDBSCAN |
|---|---:|---:|---:|---:|---:|---:|
| MNIST (70,000, 10) | K=10, ARI 0.920, NMI 0.907 (10.47s / 11.37s) | K=13, ARI 0.850, NMI 0.886 (10.97s) | 0.262–0.905 | ARI 0.785 | — | ARI 0.052 (83% noise) |
| Fashion-MNIST (70,000, 10) | K=10, ARI 0.496, NMI 0.676 (8.74s / 10.36s) | K=23, ARI 0.387, NMI 0.604 (10.31s) | 0.142–0.467 | ARI 0.412 | — | ARI 0.026 (35% noise) |
| Human immune (33,506, 16) | K=35, ARI 0.418, NMI 0.681, rF1 0.727 (2.45s / 2.69s) | K=39, ARI 0.282, NMI 0.639 (5.01s) | 0.168–0.386 | ARI 0.298 | ARI 0.318 (18.5s) | ARI 0.269 (36% noise) |
| Human heart (60,668, 66) | K=37, ARI 0.256, NMI 0.586, rF1 0.253 (6.99s / 7.81s) | K=43, ARI 0.081, NMI 0.563 (8.31s) | 0.039–0.252 | ARI 0.082 | — | ARI 0.577 (28% noise) |
| Hydra atlas (22,707, 38) | K=30, ARI 0.645, NMI 0.839, rF1 0.563 (3.03s / 3.23s) | K=37, ARI 0.611, NMI 0.823 (3.01s) | 0.367–0.617 | ARI 0.621 | ARI 0.611 (13.7s) | ARI 0.134 (52% noise) |
| Human pancreas † (16,382, 14) | K=26, ARI 0.435, NMI 0.704, rF1 0.420 (1.19s / 1.32s) | K=31, ARI 0.296, NMI 0.665 (3.17s) | 0.158–0.411 | ARI 0.316 | ARI 0.314 (9.4s) | ARI 0.111 (43% noise) |
| Human lung † (32,472, 17) | K=36, ARI 0.484, NMI 0.726, rF1 0.804 (3.83s / 4.35s) | K=41, ARI 0.427, NMI 0.734 (4.48s) | 0.224–0.484 | ARI 0.416 | ARI 0.387 (18.1s) | ARI 0.214 (40% noise) |
| PBMC 3k † (2,638, 8) | K=6, ARI 0.714, NMI 0.825, rF1 0.929 (0.14s / 0.19s) | K=8, ARI 0.928, NMI 0.901, rF1 0.929 (0.36s) | 0.141–0.928 | ARI 0.914 | ARI 0.937 (3.3s) | ARI 0.000 (100% noise) |
| Paul15 myeloid † (2,730, 19) | K=4, ARI 0.170, NMI 0.427, rF1 0.022 (0.16s / 0.18s) | K=10, ARI 0.365, NMI 0.577 (0.39s) | 0.169–0.365 | ARI 0.335 | ARI 0.340 (4.3s) | ARI 0.238 (24% noise) |

† Fixed validation sets held out during v0.1.0 design. External untouched benchmarks: mouse trachea GSE103354 (7,193 cells, 26 ionocytes): K = 7, ARI 0.812, ionocyte F1 0.762 (found in 30/30 refits after 1%–30% cell deletion), tuft F1 0.881, neuroendocrine F1 0.843; sklearn digits PCA-30: ARI 0.876.

### Megascale and online prediction (H100 GPU)

| Task | Result | Time | Memory |
|---|---|---:|---:|
| 1,000,000 × 32, 20 unequal classes incl. 0.05% rare | K = 20, ARI 1.000, rare F1 1.000 (8/8 seeds); 3/3 runs bit-identical | 5.89 s | 0.20 GB VRAM |
| 10,000,000 × 32, 20 unequal classes incl. 0.05% rare | K = 20, ARI 1.000, rare F1 1.000 | 29.59 s | 0.20 GB VRAM |
| `predict()` on MNIST, 11,211 unseen cells | 120,301 cells/s; test ARI 0.955; OOD AUROC 0.949 | 0.093 s | — |
| `predict()` on Hydra, 4,348 unseen cells | 153,074 cells/s; test ARI 0.520; OOD AUROC 0.965 | 0.028 s | — |

## Limitations

- **Empirical null model, not a universal p-value.** Steep density-gradient trajectories still split occasionally (190/192 and 46/48), extreme skewed axes (e.g. Gamma(0.3), Gamma(0.5) at 200k × 50, or Weibull(0.7) at 200k × 50) can still split into axis cones, and small non-monotone transitions occur near threshold.
- **Smooth continua, close subtypes and subsample spread.** FISSURE under-splits smooth continua (`paul15` ARI 0.170 vs. Leiden 0.365), merges two PBMC3k T/monocyte subsets (K = 6, ARI 0.714, rare F1 0.929), and on `heart_60k` full-data ARI (0.256) sits at the top of its 99%-subsample range (median 0.209, 0.205–0.255).
- **Unintegrated multi-donor batches.** Genuine donor-to-donor batch shifts in unintegrated atlases (`human_pancreas`, `human_lung`, `immune_33k`) are resolved as distinct clusters unless batches are integrated first.
- **Packed site capacity above 65,536 distinct rows.** Deterministic quadrature compresses more than 65,536 distinct locations into 65,536 weighted sites (scaling cleanly to 10M+ cells in 0.20 GB VRAM), which can blend sub-cell-scale structure when distinct populations fall inside one Voronoi cell.
- **Point-mass pairs and feature scaling.** Two exact point masses collapse to a single group when within-group scatter is identically zero, and Euclidean neighborhood geometry depends on the caller's coordinate representation.

<details><summary>Fixed internal constants and modeling choices</summary>

FISSURE exposes zero dataset-specific clustering tuning knobs. Every mathematical term is documented in [`METHOD.md`](METHOD.md); fixed modeling and runtime choices in `src/fissure/` are summarized below:

| Quantity | Value | Role |
|---|---|---|
| Pilot neighborhood mass | 2 ln n | Sets empty-ball scale and adaptive intrinsic-dimension width k |
| Heat bandwidth | min(median excess, global RMS limit L) | Closed-neighborhood shared-contact affinity measure |
| Reference memory envelope | Factor 3 in 3 J R P² B ≥ M | Square-root diffusion memory lower bound |
| Radial excess prior rate | a₀ = 1 + d / 2 (equal prior odds) | Posterior shrinkage for common non-Gaussian radial scatter |
| Quotient witness weighting | wᵢ = Rᵢ exp(−zᵢ) | Weights each block's radial reliability by 1-step variance retention |
| Chart persistence scatter | Current merged pair's W / tr(W) | Measures energy memory along the active pair's tangent |
| Packed graph capacity | 65,536 sites (uint16 neighbor IDs), 256 quadrature seeds | Memory-bounded scaling above 65,536 distinct locations |
| Tiling budgets | 32 MiB rows, 2 MiB QR, 128 MiB GPU scores | Hardware tiling only; no statistical effect |

</details>

## License and citation

Released under the [MIT License](LICENSE). See [`CITATION.cff`](CITATION.cff) for citation metadata.
