# FISSURE (v0.8.0)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF%20(v0.1.0%20preprint)-b31b1b.svg)](paper/FISSURE.pdf) [![Method](https://img.shields.io/badge/Method-v0.8.0%20derivation-2f5597.svg)](METHOD.md)

**Zero-Tuning Multiscale Statistical-Flow Hierarchical Clustering for Single-Cell and High-Dimensional Data**

https://github.com/user-attachments/assets/eb591444-1c54-4f03-8ede-07876bb745b8

*FISSURE v0.1.0 — Twenty-five in a crowd (4:49 explainer; [full 1080p60 master MP4](https://github.com/openevidence/fissure/releases/download/v0.4.1/FISSURE_explainer_1080p60.mp4)). Recorded on v0.1.0; v0.8.0 uses the unified diffusion-memory law in [`METHOD.md`](METHOD.md).*

FISSURE is a zero-tuning-knob replacement for Leiden and Louvain clustering. Instead of optimizing modularity at an arbitrary resolution, it compares how easily probability mass crosses a boundary against how long diffusion takes to forget which side a point came from, using one dimensionless equation at every scale.

## Why FISSURE?

- **Calibrated across Gaussian, heavy-tailed, skewed, single-type, and thinning nulls.** FISSURE returns K = 1 on all 6 standard 10k–15k Gaussian, Student-t₄, and curved-manifold nulls, 15 of 15 tested skewed/heavy-tailed nulls (10k–200k), 18 of 18 50D skewed-axis 200k nulls (Gamma(0.3), Gamma(0.5), Weibull(0.7)), 30 of 30 constant-density nulls (2k–200k), the 1M Gaussian null, 4 of 4 pure FACS controls, and 30 of 30 binomial-thinning nulls.
- **Exact disconnected-component independence.** Disconnected graph components are independent Markov chains and are inferred on their own empirical supports, eliminating cross-component collapse across all 7 tested 50–100 SD disconnected stacks (ARI 1.000 vs. standalone).
- **Resolves rare cell types on high-separation benchmarks.** On `rare_extreme_50k` it keeps 100% of the 50k bulk intact while recovering all 5 rare groups (ARI 0.987, rare F1 0.982), and on mouse trachea it finds the 26 ionocytes (F1 0.762) across 30 of 30 subsampled refits. For low-separation 0.2% and 0.5% FACS spike-ins, see Limitations.
- **Exact determinism and parity.** Results are bit-identical across repeated runs, random row/column shuffles, and CPU vs. CUDA GPU (1.0000 ARI parity on all 18 benchmarks), with 0.20 GB peak VRAM at 1M–10M cells and online `predict()` at 108k–150k cells/s.

## How it works

1. **Component-factorized empirical support.** Rows are translated, scaled by a global spread, and compressed to at most 65,536 deterministic quadrature sites above capacity. Whenever the reversible contact graph splits into disconnected components, each component is inferred on its own support and composed into one canonical hierarchy.
2. **Connected boundary proposals.** One-step Markov stability (smart local moving + spectral sweeps) followed by conditional information refinement proposes candidate boundaries without deciding which populations exist.
3. **One unified merge law.** Adjacent blocks merge whenever full-component diffusion across the cut (including exact DC Schur-complement parallel bypass $\kappa$) is fast relative to the pair's mixing time and profile support (see [`METHOD.md`](METHOD.md)):

$$
3 \, J \, R \, P^2 \, B \, \kappa \;\ge\; M
$$

4. **Hierarchy and online transfer.** Fitted leaves are ordered into a SciPy-compatible `linkage_` tree for `cut(k)`, and `predict()` / `predict_proba()` score unseen queries via closed-neighborhood Shepard interpolation.

### What's new in v0.8.0

- **Disconnected-component Markov factorization:** Disconnected graph components now infer independently on their own empirical supports and compose canonically into `linkage_`, `cut(k)`, `predict_proba()`, and `h5ad` files. Fixes all 7 tested 50–100 SD disconnected stacks (`duo_koh` beside `zeisel2015_cortex`: K 1 → 9, ARI 0.000 → 1.000; 10 SD shares 2,564 cross-edges and stays connected) and unlocks 10M nested multi-organ recovery (24/24 classes, 0.005% rare F1 0.921, 0.20 GB VRAM) while remaining bit-identical on all single-component datasets.
- **Exact DC Schur-complement bypass (`s = 0`):** Replaces induced two-block conductance with the exact quotient Laplacian Schur complement $\kappa = C_{\mathrm{DC}}(i, j) / Q_{ij}$ (zero frequency knob, zero new constants). Eliminates 50D packed-Voronoi skewed-axis shattering (9/9 → 0/9 on the open cross; 0/18 including 9 extra in-family seeds; 15/15 tested skewed/heavy-tailed nulls K = 1) and cuts Zeisel log1p Poisson depth splits from 10/10 to 6/10 (0/5 Pearson, 0/5 binarised).
- **Finite-sample Wishart effective-rank contraction:** Contracts each block's radial excess degrees of freedom by $h_i / (h_i + d)$ ($h_i = m_i - 1$), rescuing `mixology_sc_dropseq` (N = 225, D = 50: K 1 → 3, ARI 0.000 → 0.870) while keeping 0 of 40 false splits on paired small-N high-D nulls and 0 extra over-split open datasets (over/exact/under 3/8/6).
- **Empty `(N, 0)` latents and integer-checked depth diagnostics:** Zero-column `(N, 0)` matrices now emit a `UserWarning` and return a valid K = 1 model. `fissure.tl.fissure()` reports continuous per-split Spearman depth correlations in `adata.uns[key_added]["depth_association"]` strictly from in-memory integer count matrices (emitting a `UserWarning` and `source="none"` when `layers['counts']` holds non-integer floats, recording `source="none"` quietly on float `raw.X`/`adata.X`, and skipping backed HDF5/Zarr matrices with `source="backed_skipped"`).
- **Independent open-tier summary (17 labeled datasets):** Calibration and component-isolation release: total open-null false splits drop from 20/105 to 7/105 (and 27 additional skewed/heavy-tailed seeds (70k–400k, 21 at 200k) from 16/27 to 0/27, including 8 outside the tested distribution families). Against v0.7.1, open-17 ARI is 2 wins, 13 ties, 2 losses (mean 0.686 → 0.732 vs. 0.515 default Leiden; driven by rescuing `mixology_sc_dropseq` 0.000 → 0.870, while the other 16 sets average 0.729 → 0.723) and macro-F1 is 0.716 → 0.741 (vs. 0.709).
- **Honest tradeoffs vs. v0.7.1:** Exact full-graph DC resistance and 1-stage Wishart trade small accuracy drops on `davie2018_drosophila_57k` (K 76 → 60, ARI 0.251 → 0.158), `fmnist_70k` (K 10 → 8, ARI 0.496 → 0.448), `digits` PCA-30 (0.876 → 0.829), `paul15` (0.170 → 0.146), `human_lung` (0.484 → 0.471), `heart_60k` (ARI 0.256 → 0.250, rare F1 0.253 → 0.217), `hydra_22k` (0.645 → 0.637; online test ARI 0.576 → 0.477), `immune_33k` (0.418 → 0.417), and `zheng_facs_rare_0p5pct` (ARI 0.980 → 0.957, rare F1 0.503 → 0.491); the 9-dataset mean is 0.493 vs. 0.504. Per-component fitting increases runtime on multi-component datasets (`hierarchical_tree_30k` 1.36 → 4.75 s, `multiscale_imbalanced_40k` 1.88 → 5.06 s, 20-component 1M/10M flat 5.89 / 29.59 s → 101.0 / 218.1 s at 0.20 GB VRAM) and adds ~40 MB peak RSS (zero full-matrix float64 copy in `tl.fissure`), while single-component datasets have zero runtime slowdown (1M Gaussian 10.85 s, MNIST 8.54 s).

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

| Dataset | **FISSURE v0.8.0** (GPU / CPU) | Leiden (1.0) | Louvain | PhenoGraph | HDBSCAN |
|---|---:|---:|---:|---:|---:|
| Isotropic 50D Gaussian (10k) | **1** (1.04s / 1.12s) | 36 | 33 | 16 | 0 (100% noise) |
| Anisotropic 50D Gaussian (10k) | **1** (0.65s / 0.70s) | 10 | 8 | 9 | 0 (100% noise) |
| Heavy-tailed Student-t₄ 50D (10k) | **1** (0.65s / 0.70s) | 9 | 9 | 7 | 0 (100% noise) |
| 3D Swiss roll (15k) | **1** (3.18s / 2.93s) | 53 | 52 | 37 | 2 (8% noise) |
| Smooth trajectory (10k) | **1** (0.51s / 0.57s) | 10 | 10 | 10 | 3 (97% noise) |
| Curved uniform sheet (10k) | **1** (0.62s / 0.70s) | 12 | 10 | 12 | 4 (97% noise) |
| 1M-cell 32D Gaussian (1M) | **1** (10.85s, 0.20 GB) | — | — | — | — |

Extended multi-seed null checks:

- Smooth density-gradient trajectories (uniform, exp, half-normal, beta): 190/192 K = 1; steep beta trajectory: 46/48 K = 1
- Closed 10D ring (N = 2k): 20/20 K = 1; 5D Cauchy (N = 2k): 20/20 K = 1; 2D banana (N = 3k): 20/20 K = 1; paired small-N high-D nulls (N = 225, D = 50): 40/40 K = 1
- Constant-density structureless nulls (50D Gaussian and 2D disc at 2k, 20k, and 200k): 30/30 K = 1
- Skewed and heavy-tailed axes (10k–200k): 15/15 tested distributions (Gamma(0.2/0.3/0.5/1/2), Exp(1), Weibull(0.5/0.7), LogNormal(0.5/1.0), Laplace 60k/200k, Student-t₃ 200k) return K = 1; 50D 3×2×3 skewed-axis cross + 9 extra in-family 200k seeds: 0/9 at 40k and 0/18 at 200k

### Resolution limit and 3-level hierarchy

| Benchmark | Metric | **FISSURE v0.8.0** (GPU / CPU) | Leiden (res=1.0) | Leiden (res=0.2) | Louvain | HDBSCAN |
|---|---|---:|---:|---:|---:|---:|
| `rare_extreme_50k` (50k giant + five 0.05%–0.2% rare) | K / ARI / rare F1 / giant intact | **K=6, ARI 0.987, rF1 0.982, 100%** (4.80s / 5.54s) | K=11, ARI 0.006, rF1 0.939, 24% | K=6, ARI 0.990, rF1 0.986, 100% | K=13, ARI 0.004 | K=2, ARI -0.001 (71% noise) |
| `multiscale_imbalanced_40k` (200× imbalance, 3 levels) | Leaf / Mid / Super ARI | **1.000 / 1.000 / 1.000** (K=26, 5.06s / 5.91s) | 1.000 (flat) | 1.000 (flat) | 1.000 (flat) | 1.000 (0% noise) |
| `hierarchical_tree_30k` (3 → 12 → 60 nested) | Leaf / Mid / Super ARI | **1.000 / 1.000 / 1.000** (K=60, 4.75s / 5.25s) | 1.000 (flat) | 1.000 (flat) | 1.000 (flat) | 1.000 (0% noise) |

### Real high-dimensional and single-cell atlases

![Real and single-cell benchmarks and runtime scaling](figures/fig2_benchmarks_and_blind_eval.png)

| Dataset (N, true K) | **FISSURE v0.8.0** (GPU / CPU) | Leiden (res=1.0) | Leiden sweep (0.2–5.0) ARI | Louvain | PhenoGraph | HDBSCAN |
|---|---:|---:|---:|---:|---:|---:|
| MNIST digits (70,000, 10) | K=10, ARI 0.920, NMI 0.907 (8.54s / 9.98s) | K=13, ARI 0.850, NMI 0.886 (10.97s) | 0.262–0.905 | ARI 0.785 | — | ARI 0.052 (83% noise) |
| Fashion-MNIST (70,000, 10) | K=8, ARI 0.448, NMI 0.664 (9.23s / 10.73s) | K=23, ARI 0.387, NMI 0.604 (10.31s) | 0.142–0.467 | ARI 0.412 | — | ARI 0.026 (35% noise) |
| Human immune (33,506, 16) | K=34, ARI 0.417, NMI 0.677, rF1 0.727 (3.11s / 3.83s) | K=39, ARI 0.282, NMI 0.639 (5.01s) | 0.168–0.386 | ARI 0.298 | ARI 0.318 (18.5s) | ARI 0.269 (36% noise) |
| Human heart (60,668, 66) | K=35, ARI 0.250, NMI 0.574, rF1 0.217 (6.88s / 7.83s) | K=43, ARI 0.081, NMI 0.563 (8.31s) | 0.039–0.252 | ARI 0.082 | — | ARI 0.577 (28% noise) |
| Hydra atlas (22,707, 38) | K=28, ARI 0.637, NMI 0.834, rF1 0.561 (2.94s / 3.18s) | K=37, ARI 0.611, NMI 0.823 (3.01s) | 0.367–0.617 | ARI 0.621 | ARI 0.611 (13.7s) | ARI 0.134 (52% noise) |
| Human pancreas † (16,382, 14) | K=26, ARI 0.435, NMI 0.705, rF1 0.420 (1.16s / 1.28s) | K=31, ARI 0.296, NMI 0.665 (3.17s) | 0.158–0.411 | ARI 0.316 | ARI 0.314 (9.4s) | ARI 0.111 (43% noise) |
| Human lung † (32,472, 17) | K=33, ARI 0.471, NMI 0.714, rF1 0.804 (3.82s / 4.22s) | K=41, ARI 0.427, NMI 0.734 (4.48s) | 0.224–0.484 | ARI 0.416 | ARI 0.387 (18.1s) | ARI 0.214 (40% noise) |
| PBMC 3k † (2,638, 8) | K=6, ARI 0.714, NMI 0.825, rF1 0.929 (0.13s / 0.15s) | K=8, ARI 0.928, NMI 0.901, rF1 0.929 (0.36s) | 0.141–0.928 | ARI 0.914 | ARI 0.937 (3.3s) | ARI 0.000 (100% noise) |
| Paul15 myeloid † (2,730, 19) | K=4, ARI 0.146, NMI 0.392, rF1 0.019 (0.17s / 0.18s) | K=10, ARI 0.365, NMI 0.577 (0.39s) | 0.169–0.365 | ARI 0.335 | ARI 0.340 (4.3s) | ARI 0.238 (24% noise) |

† Fixed validation sets held out during v0.1.0 design (9-dataset mean ARI 0.493). External benchmarks: mouse trachea GSE103354 (7,193 cells, 26 ionocytes): K = 7, ARI 0.812, ionocyte F1 0.762 (found in 30/30 refits after 1%–30% cell deletion), tuft F1 0.881, neuroendocrine F1 0.843; sklearn digits PCA-30: K = 11, ARI 0.829.

### Megascale and online prediction (H100 GPU, FISSURE v0.8.0)

| Task | Result | Time | Memory |
|---|---|---:|---:|
| 1,000,000 × 32, 20 disconnected classes incl. 0.05% rare | K = 20, ARI 1.000, rare F1 1.000 (8/8 seeds); 3/3 runs bit-identical | 101.04 s | 0.20 GB VRAM |
| 10,000,000 × 32, 20 disconnected classes incl. 0.05% rare | K = 20, ARI 1.000, rare F1 1.000 | 218.09 s | 0.20 GB VRAM |
| 10,000,000 × 32, 20 disconnected organs w/ 24 nested subtypes (0.005% rare) | K = 24, macro-F1 0.982, 0.005% rare F1 0.921, 18/18 homogeneous intact | 212.5 s | 0.20 GB VRAM |
| `predict()` on MNIST, 11,211 unseen cells | 107,706 cells/s; test ARI 0.953; OOD AUROC 0.949 | 0.104 s | — |
| `predict()` on Hydra, 4,348 unseen cells | 150,356 cells/s; test ARI 0.477; OOD AUROC 0.964 | 0.029 s | — |

## Known limitations (v0.8.0)

- **Connected 1-edge bridges still couple distant clusters:** Component factorization decouples strictly disconnected components (0 cross-edges at 50 or 100 pooled SD), whereas a single weak bridge edge (`n_cc = 1`, e.g. 1e-6 contact or a dense 10 SD overlap with 2,564 cross-edges) still allows global centering to collapse `duo_koh` (K 9 → 1) beside `zeisel2015_cortex`; at intermediate connected offsets (`n_cc = 1`), `duo_koh` ARI is lower than v0.7.1 (2 SD: 0.93 → 0.36; 8 SD: 0.44 → 0.24).
- **Rare populations at 0.2% and 0.5%:** On 10x FACS-sorted spike-ins (10,000 CD14 and CD4 bulk plus CD19 B and CD56 NK), FISSURE returns K = 2 at 0.2% (20 cells each; rare F1 0.010 vs. 0.636 default Leiden) and K = 3 at 0.5% (50 cells each; rare F1 0.491 vs. 0.843 default Leiden, 0.965 PhenoGraph). Mean rare F1 across the 5 open datasets containing `<1%` classes is 0.276.
- **Small datasets near the continuous overlap limit:** `duo_trapnell` (222 cells, 3 myoblast timepoints at 50 PCs) still returns K = 1 (ARI 0.000); T24 vs. T48 sits near the continuous overlap limit (d' = 1.78).
- **Depth-only nulls under wide-depth log1p PCA:** On Zeisel 2015 STRT-seq Poisson depth-preserving redraws, log1p PCA splits into K = 2 in 6 of 10 runs (3 of 5 unscaled, 3 of 5 scaled; down from 10 of 10 in v0.7.1). Pearson-residual PCA and binarised counts both give 0 of 5 splits, and 10x Zhengmix4eq gives 0 of 15. For wide-depth count protocols, use Pearson-residual PCA before clustering.
- **Continuous-manifold and trajectory nulls:** Steep density-gradient trajectories split occasionally (190 of 192 and 46 of 48 K = 1), and 1 of 10 continuous-manifold nulls splits into K = 2 (smooth 50D trajectory seed 5003; 0 of 5 on Swiss roll 10k).
- **Multi-component megascale runtime:** Because each disconnected component is inferred at up to 65,536 sites, a 20-component flat 1M atlas runs in 101.0 s (vs. 5.89 s when packed into one shared 65,536-site table), while single-component datasets see zero slowdown.
- **Novelty detection, smooth continua, and batches:** On Zhengmix8eq leave-2-out pairs, `predict_proba()` mean OOD AUROC is 0.785 (0.998 on B/CD14 vs. 0.657–0.666 on overlapping T-cell pairs). FISSURE under-splits smooth continua (`paul15` ARI 0.146 vs. Leiden 0.365), merges two PBMC3k subsets (K = 6, ARI 0.714), and resolves unintegrated donor batch shifts unless batches are integrated first.
- **Packed site capacity above 65,536 rows (per component) and point masses:** Within a single connected component above 65,536 distinct rows, deterministic quadrature compresses rows into 65,536 weighted sites (and float32 Voronoi boundaries can show minor rounding under random 50D rotations, e.g. 0.988 ARI on `pbmc68k` vs. 1.000 on unpacked sets). Two exact point masses with zero scatter collapse to one group.

<details><summary>Fixed internal constants and modeling choices</summary>

FISSURE exposes zero dataset-specific clustering tuning knobs (open constant-cliff rows remaining: 0). Every mathematical term is documented in [`METHOD.md`](METHOD.md); fixed modeling and runtime choices in `src/fissure/` are summarized below:

| Quantity | Value | Role |
|---|---|---|
| Pilot neighborhood mass | 2 ln n | Sets empty-ball scale and adaptive intrinsic-dimension width k |
| Heat bandwidth | min(median excess, global RMS limit L) | Closed-neighborhood shared-contact affinity measure |
| Reference memory envelope | Factor 3 in 3 J R P² B κ ≥ M | Square-root diffusion memory lower bound |
| Parallel bypass factor | Exact DC Schur complement κ (s = 0) | Restores parallel quotient conductance (perturbing κ − 1: 0.5× gives 4/18 skewed splits; 1×/2×/4× give 0/18) |
| Finite-sample Wishart factor | hᵢ / (hᵢ + d), hᵢ = mᵢ − 1 | Contracts small-block radial degrees of freedom in d dimensions |
| Radial excess prior rate | a₀ = 1 + (d / 2) Σ sᵢ hᵢ / (hᵢ + d) | Posterior shrinkage for common non-Gaussian radial scatter |
| Quotient witness weighting | wᵢ = Rᵢ exp(−zᵢ) | Weights each block's radial reliability by 1-step variance retention |
| Chart persistence scatter | Current merged pair's W / tr(W) | Measures energy memory along the active pair's tangent |
| Packed graph capacity | 65,536 sites per component (uint16 IDs), 256 quadrature seeds | Memory-bounded scaling above 65,536 distinct locations |
| Tiling budgets | 32 MiB rows, 2 MiB QR, 128 MiB GPU scores | Hardware tiling only; no statistical effect |

</details>

## License and citation

Released under the [MIT License](LICENSE). See [`CITATION.cff`](CITATION.cff) for citation metadata.
