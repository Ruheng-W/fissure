# FISSURE (v0.10.0)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF%20(v0.1.0%20preprint)-b31b1b.svg)](paper/FISSURE.pdf) [![Method](https://img.shields.io/badge/Method-v0.10.0%20derivation-2f5597.svg)](METHOD.md)

**Zero-Tuning Multiscale Statistical-Flow Hierarchical Clustering for Single-Cell and High-Dimensional Data**

https://github.com/user-attachments/assets/eb591444-1c54-4f03-8ede-07876bb745b8

*FISSURE v0.1.0 — Twenty-five in a crowd (4:49 explainer; [full 1080p60 master MP4](https://github.com/openevidence/fissure/releases/download/v0.4.1/FISSURE_explainer_1080p60.mp4)). Recorded on v0.1.0; v0.10.0 uses the unified local diffusion-memory law in [`METHOD.md`](METHOD.md).*

FISSURE is a zero-tuning-knob replacement for Leiden and Louvain clustering. Instead of optimizing modularity at an arbitrary resolution, it compares how easily probability mass crosses a boundary against how long diffusion takes to forget which side a point came from, using one dimensionless equation at every scale.

## Why FISSURE?

- **Calibrated across depth, Gaussian, heavy-tailed, skewed, and thinning nulls.** FISSURE returns 1/105 open-null false splits (0/30 Poisson depth, 0/30 thinning, 0/8 pure FACS, 0/9 bypass, 0/18 50D skewed, 1/10 smooth manifold) and 15/15 tested skewed/heavy-tailed nulls (10k–200k).
- **Component and weak-bridge isolation.** Each disconnected component's fit matches a standalone fit of its rows (while joint graph connectivity determines components), and 2-vertex-connected scope plus local background isolate 1-edge, 1-midpoint, and 2-edge bridges (`duo_koh` ARI 1.000 vs. standalone).
- **Resolves rare cell types on high-separation benchmarks.** On `rare_extreme_50k` it keeps 100% of the 50k bulk intact while recovering all 5 rare groups (ARI 0.987, rare F1 0.982), finds 26 mouse trachea ionocytes (F1 0.762, 30/30 refits), and reaches 0.965 rare F1 at 0.5% FACS spike-ins.
- **Exact determinism and fast parallel scaling.** Results are bit-identical across repeated runs and random row shuffles, with 1.0000 ARI across tested column shuffles and CPU vs. CUDA GPU, 0.20 GB VRAM at 1M–10M cells, and online `predict()` at 143k–160k cells/s.

## How it works

1. **Unbiased empirical support and component factorization.** Above 65,536 rows per component, deterministic quadrature compresses points to weighted Voronoi sites while tracking exact Chan–Welford within-site spread $v_i$ for unbiased k-NN distances $\|\mu_i - \mu_j\|^2 + v_i + v_j$. Disconnected components run in parallel over shared memory, byte-identical to serial execution.
2. **Biconnected pilot scope and boundary proposals.** Tarjan 2-vertex-connected blocks scope local widths without dropping contacts. One-step Markov stability (with permutation-equivariant 2-step return initialization) and conditional information refinement propose candidate boundaries.
3. **One unified local merge law.** Adjacent blocks merge whenever diffusion across the cut (with exact DC Schur bypass $\kappa$, local modularity-quotient background, signed directional scale-gradient discount, and 2-state Markov persistence conditioning) is fast relative to mixing time (see [`METHOD.md`](METHOD.md)):

$$
3 \, J \, R \, P^2 \, B \, \kappa \;\ge\; M
$$

4. **Hierarchy and online transfer.** Fitted leaves form a SciPy-compatible `linkage_` tree for `cut(k)`, and `predict()` / `predict_proba()` score unseen queries via closed-neighborhood Shepard interpolation.

### What's new in v0.10.0

- **Zero-KDE inverse 1D Fisher scale-gradient residualization:** Scale-standardized per-block ridge predictors weighted by the squared inverse 1D Fisher F-ratio cut unscaled pure CD14 monocyte Poisson splits 28/30 → 1/30 (0/30 scaled; 0/240 on 4 other pure FACS types) and top-variance 10× Zeisel ramps 10/10 → 0/10 (fresh 30/30 → 0/30; Scanpy HVG ramps remain 3/10 → 5/10, fresh 17/30 → 15/30).
- **Calibration and discount-weight sensitivity:** Holds 1/105 open nulls, 0/120 Zeisel-30, 1/24 64–100D skewed (3/24 extra seeds, matching v0.9.0), 0/9 fresh 200k, 0/3 `Gamma(0.2)` 400k, 2/27 OOF, cones 462/1,000, and fresh CD14 28 → 0/30. Varying discount weight (0.5×/2×) or `inv_f` exponent (1–4) keeps atlases and Zeisel-30 flat while shifting 10× ramps (top-var 3/0/0, HVG 7/5/1).
- **Fused single-GEMM dual-metric k-NN above 65,536 rows:** Extracts raw Euclidean prediction radii and spread-corrected neighbors in one pass with FLOP-scaled zero-copy ranking (byte-identical outputs). Speeds up MNIST 11.25 → 10.27 s GPU (13.43 → 12.14 s CPU), 1M 26.33 → 23.53 s, 10M flat 102.46 → 93.60 s, 10M nested 97.7 → 89.9 s, and `predict()` 109k → 143k cells/s.
- **Numerical and API hygiene:** Recomputes surviving external weights in `coarsen()` as exact positive sums (eliminating floating-point cancellation drift), resets all fitted attributes cleanly on zero-feature `(N, 0)` refits, removes dead helpers, and adds 5 regression tests (76 passed CUDA / 75 passed CPU).
- **Tradeoffs and open frontier:** Non-log1p CD14 views still split (`raw` PCA 15 → 12/30; `binary` PCA 28/30), `gastrulation_full` shifts 0.304 → 0.299 (10-atlas mean 0.4911 → 0.4906; `packer2019` named-only 0.568 vs. 0.507 in v0.8.0), and GPU-run peak host RSS rises 60–190 MB at 33k–1M (10M flat drops 8,410 → 8,401 MB).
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

| Dataset | **FISSURE v0.10.0** (GPU / CPU) | Leiden (1.0) | Louvain | PhenoGraph | HDBSCAN |
|---|---:|---:|---:|---:|---:|
| Isotropic 50D Gaussian (10k) | **1** (1.11s / 1.17s) | 36 | 33 | 16 | 0 (100% noise) |
| Anisotropic 50D Gaussian (10k) | **1** (0.71s / 0.80s) | 10 | 8 | 9 | 0 (100% noise) |
| Heavy-tailed Student-t₄ 50D (10k) | **1** (0.73s / 0.81s) | 9 | 9 | 7 | 0 (100% noise) |
| 3D Swiss roll (15k) | **1** (3.22s / 3.32s) | 53 | 52 | 37 | 2 (8% noise) |
| Smooth trajectory (10k) | **1** (0.56s / 0.64s) | 10 | 10 | 10 | 3 (97% noise) |
| Curved uniform sheet (10k) | **1** (0.68s / 0.79s) | 12 | 10 | 12 | 4 (97% noise) |
| 1M-cell 32D Gaussian (1M) | **1** (13.96s, 0.20 GB) | — | — | — | — |

Extended multi-seed null checks:

- Smooth density-gradient trajectories: 191/192 K = 1; steep beta trajectory: 48/48 K = 1; 33 straight-ray nulls (incl. 20:1 Gaussian): 0/33 splits
- Closed 10D ring (2k): 20/20; 5D Cauchy (2k): 20/20; 2D banana (3k): 20/20; paired small-N high-D (N = 225, D = 50): 40/40; constant-density 2k–200k: 30/30; disconnected & 1-edge bridged 2×10k Gaussians: 0/5 each
- Depth & crossed nulls: 0/30 open Poisson depth, 0/30 thinning, 0/20 non-log1p depth, 0/20 depth×thinning, 0/30 skewed×depth, 1/20 heavy-tail×ray (crossed 1/70); fresh 30-seed Zeisel log1p: 0/30 unscaled and 0/30 scaled across both 30-seed families (vs. 16–20/30 and 21–25/30 in v0.8.0)
- Skewed and heavy-tailed axes: 15/15 tested 10k–200k nulls K = 1; 0/9 at 40k and 0/18 at 200k (50D); 0/3 `Gamma(0.2)` 400k; 0/27 (vs. 2/27, seeds 7700+) and 1/27 (vs. 0/27, seeds 0+) additional skewed; 1/24 across 64–100D 200k (vs. 6/24 in v0.8.0); 0/10 40k lognormal/t₃; 2/27 unseen out-of-family

### Resolution limit and 3-level hierarchy

| Benchmark | Metric | **FISSURE v0.10.0** (GPU / CPU) | Leiden (res=1.0) | Leiden (res=0.2) | Louvain | HDBSCAN |
|---|---|---:|---:|---:|---:|---:|
| `rare_extreme_50k` (50k giant + five 0.05%–0.2% rare) | K / ARI / rare F1 / giant intact | **K=6, ARI 0.987, rF1 0.982, 100%** (5.16s / 6.09s) | K=11, ARI 0.006, rF1 0.939, 24% | K=6, ARI 0.990, rF1 0.986, 100% | K=13, ARI 0.004 | K=2, ARI -0.001 (71% noise) |
| `multiscale_imbalanced_40k` (200× imbalance, 3 levels) | Leaf / Mid / Super ARI | **1.000 / 1.000 / 1.000** (K=26, 3.37s / 2.37s) | 1.000 (flat) | 1.000 (flat) | 1.000 (flat) | 1.000 (0% noise) |
| `hierarchical_tree_30k` (3 → 12 → 60 nested) | Leaf / Mid / Super ARI | **1.000 / 1.000 / 1.000** (K=60, 1.50s / 1.70s) | 1.000 (flat) | 1.000 (flat) | 1.000 (flat) | 1.000 (0% noise) |

### Real high-dimensional and single-cell atlases

![Real and single-cell benchmarks and runtime scaling](figures/fig2_benchmarks_and_blind_eval.png)

| Dataset (N, true K) | **FISSURE v0.10.0** (GPU / CPU) | Leiden (res=1.0) | Leiden sweep (0.2–5.0) ARI | Louvain | PhenoGraph | HDBSCAN |
|---|---:|---:|---:|---:|---:|---:|
| MNIST digits (70,000, 10) | K=10, ARI 0.918, NMI 0.905 (10.27s / 12.13s) | K=13, ARI 0.850, NMI 0.886 (10.97s) | 0.262–0.905 | ARI 0.785 | — | ARI 0.052 (83% noise) |
| Fashion-MNIST (70,000, 10) | K=8, ARI 0.447, NMI 0.662 (10.02s / 11.30s) | K=23, ARI 0.387, NMI 0.604 (10.31s) | 0.142–0.467 | ARI 0.412 | — | ARI 0.026 (35% noise) |
| Human immune (33,506, 16) | K=39, ARI 0.426, NMI 0.693, rF1 0.727 (3.28s / 4.04s) | K=39, ARI 0.282, NMI 0.639 (5.01s) | 0.168–0.386 | ARI 0.298 | ARI 0.318 (18.5s) | ARI 0.269 (36% noise) |
| Human heart (60,668, 66) | K=35, ARI 0.250, NMI 0.574, rF1 0.217 (7.37s / 8.10s) | K=43, ARI 0.081, NMI 0.563 (8.31s) | 0.039–0.252 | ARI 0.082 | — | ARI 0.577 (28% noise) |
| Hydra atlas (22,707, 38) | K=28, ARI 0.637, NMI 0.834, rF1 0.561 (3.25s / 3.47s) | K=37, ARI 0.611, NMI 0.823 (3.01s) | 0.367–0.617 | ARI 0.621 | ARI 0.611 (13.7s) | ARI 0.134 (52% noise) |
| Human pancreas † (16,382, 14) | K=26, ARI 0.435, NMI 0.705, rF1 0.420 (1.32s / 1.45s) | K=31, ARI 0.296, NMI 0.665 (3.17s) | 0.158–0.411 | ARI 0.316 | ARI 0.314 (9.4s) | ARI 0.111 (43% noise) |
| Human lung † (32,472, 17) | K=33, ARI 0.471, NMI 0.714, rF1 0.804 (4.09s / 4.51s) | K=41, ARI 0.427, NMI 0.734 (4.48s) | 0.224–0.484 | ARI 0.416 | ARI 0.387 (18.1s) | ARI 0.214 (40% noise) |
| PBMC 3k † (2,638, 8) | K=8, ARI 0.938, NMI 0.919, rF1 0.929 (0.20s / 0.17s) | K=8, ARI 0.928, NMI 0.901, rF1 0.929 (0.36s) | 0.141–0.928 | ARI 0.914 | ARI 0.937 (3.3s) | ARI 0.000 (100% noise) |
| Paul15 myeloid † (2,730, 19) | K=5, ARI 0.228, NMI 0.498, rF1 0.022 (0.19s / 0.20s) | K=10, ARI 0.365, NMI 0.577 (0.39s) | 0.169–0.365 | ARI 0.335 | ARI 0.340 (4.3s) | ARI 0.238 (24% noise) |

† Fixed validation sets held out during v0.1.0 design (9-dataset mean ARI 0.528). External sets: mouse trachea GSE103354 (7,193 cells, 26 ionocytes): K = 7, ARI 0.812, ionocyte F1 0.762 (30/30 refits), tuft F1 0.881, neuroendocrine F1 0.843. C. elegans embryogenesis (`packer2019`, 89,701 / 54,649 named): all-cell ARI 0.345 / named ARI 0.568; 10 additional atlases mean ARI 0.491.

### Megascale and online prediction (H100 GPU, FISSURE v0.10.0)

| Task | Result | Time | Memory |
|---|---|---:|---:|
| 1,000,000 × 32, 20 disconnected classes incl. 0.05% rare | K = 20, ARI 1.000, rare F1 1.000 (8/8 seeds); 3/3 runs bit-identical | 23.53 s | 0.20 GB VRAM |
| 10,000,000 × 32, 20 disconnected classes incl. 0.05% rare | K = 20, ARI 1.000, rare F1 1.000 | 93.60 s | 0.20 GB VRAM |
| 10,000,000 × 32, 20 disconnected organs w/ 24 nested subtypes (0.005% rare) | K = 23, macro-F1 0.961, 0.005% rare F1 0.927, 18/18 homogeneous intact | 89.9 s | 0.20 GB VRAM |
| `predict()` on MNIST, 11,211 unseen cells | 142,618 cells/s; test ARI 0.953; OOD AUROC 0.949 | 0.079 s | — |
| `predict()` on Hydra, 4,348 unseen cells | 160,345 cells/s; test ARI 0.483; OOD AUROC 0.964 | 0.027 s | — |

## Known limitations (v0.10.0)

- **Rare populations at 0.2%:** On 10x FACS spike-ins (10,000 bulk plus 20 CD19 B and 20 CD56 NK), FISSURE returns K = 2 (rare F1 0.005 vs. 0.636 default Leiden), while 0.5% reaches 0.965 (mean rare F1 across 5 open `<1%` datasets is 0.369). On `davie2018_drosophila_57k`, ARI is 0.159 (K = 58 vs. 116 fine subtypes).
- **Non-log1p pure-monocyte depth nulls:** Unscaled log1p CD14 monocyte Poisson redraws now have 1/30 false splits (vs. 28/30 in v0.9.0; 0/30 scaled; 0/240 across 4 other pure FACS types), while raw-count PCA (12/30) and binary-presence PCA (28/30) redraws still split.
- **Extreme depth ramps and shuffled marginals:** Top-variance 10× Zeisel ramps drop 10/10 → 0/10 (0/10 Zhengmix4eq), while Scanpy HVG 10× Zeisel ramps still split (5/10 vs. 3/10 in v0.9.0; fresh 15/30 vs. 17/30). Column-shuffled gene marginals (see [`METHOD.md`](METHOD.md)) split Zeisel from 5k (5/5 at 5k–35k, 2/2 at 200k) and PBMC68k from 35k (0/5 at 5k–10k, 5/5 at 35k, 1/2 at 200k).
- **Bridge chains, tiny blobs, and intermediate offsets:** 1-edge, 1-midpoint, and 2-edge bridges isolate cleanly, whereas a chain of 4+ bridge cells between distant organs collapses `duo_koh`, 5–14 cell blobs merge, and dense 2–10 SD connected offsets stay at 0.06–0.56 ARI.
- **Continuous manifolds, cones, and extreme tails:** 1 of 10 smooth 50D trajectory nulls splits (seed 5003; 191/192 and 48/48 multi-seed), 2 of 27 unseen out-of-family draws split via 2-singleton tails (`pareto(3)` 70k and `t(3.5)` 150k), and two-cluster exponential cones resolve 462/1,000 (vs. 461/1,000 in v0.9.0).
- **Novelty detection, smooth continua, and batches:** On Zhengmix8eq leave-2-out pairs, `predict_proba()` mean OOD AUROC is 0.785 (0.998 on B/CD14 vs. 0.657–0.666 on overlapping T-cell pairs). Smooth continua under-split (`paul15` ARI 0.228 vs. Leiden 0.365), and unintegrated donor batch shifts require integration first.
- **Packed capacity above 65,536 rows:** Deterministic quadrature compresses components above 65,536 rows into 65,536 sites (float32 Voronoi rounding flips 1/35 orthogonal rotations on `pbmc68k`; 100% invariant on unpacked sets). Exact point masses with zero scatter collapse to one group.
- **Parallel helper footprint:** Multi-component parallel fits keep one ~324 MB helper and 2-fd `socketpair` alive until exit (0 growth thereafter), keep 10M flat parent `VmHWM` around 8,401 MB, and record `device='cpu'` on pooled sub-models.

<details><summary>Fixed internal constants and modeling choices</summary>

FISSURE exposes zero dataset-specific clustering tuning knobs. Every mathematical term is documented in [`METHOD.md`](METHOD.md); fixed modeling and runtime choices in `src/fissure/` are summarized below:

| Quantity | Value | Role |
|---|---|---|
| Pilot neighborhood mass | 2 ln n (scoped per Tarjan biconnected block) | Sets empty-ball scale and adaptive intrinsic-dimension width k |
| Heat bandwidth & contour | min(median excess, RMS limit L), `flow**4` contour | Shared-contact affinity measure and smooth contour weighting |
| Proposal objective | 1 + log(total / volume) with unit prior weights | One-step Markov stability proposal objective |
| Reference memory envelope | Factor 3 in 3 J R P² B κ ≥ M, unit pseudo-obs | Square-root diffusion memory lower bound |
| Parallel bypass factor | Exact DC Schur complement κ (s = 0) | Restores parallel quotient conductance |
| Finite-sample Wishart factor | hᵢ / (hᵢ + d), hᵢ = mᵢ − 1 | Contracts small-block radial degrees of freedom |
| Local background & radial rate | Q_mod L_W⁺ weights hᵤ = 1/(1 + η), Q₀ excess | Localizes origin, witness count wᵢ = exp(−zᵢ), and radial scatter |
| Scale-gradient residualization | min(S₀, S_adj)/(1 + s_A + s_B), s_b = ½ rank inv_f² G_b f_b | Inverse 1D Fisher-weighted per-block ridge scale residualization |
| Two-state persistence | λ_persist = 1 − W_AB / m_AB | Conditions chart resistance odds against pure anti-communities |
| Unbiased Voronoi spread | ‖μᵢ − μⱼ‖² + vᵢ + vⱼ above 65,536 sites | Chan–Welford within-site spread in k-NN ranking |
| Packed graph & tiling | 65,536 sites/comp, 256 seeds, 32/2/128 MiB tiles | Hardware scaling only; 15 s pool handshake timeout, `sys.frozen` skip |

</details>

## License and citation

Released under the [MIT License](LICENSE). See [`CITATION.cff`](CITATION.cff) for citation metadata.
