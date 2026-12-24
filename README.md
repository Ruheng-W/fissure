# FISSURE (v0.13.0)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF%20(v0.1.0%20preprint)-b31b1b.svg)](paper/FISSURE.pdf) [![Method](https://img.shields.io/badge/Method-v0.13.0%20derivation-2f5597.svg)](METHOD.md)

**Zero-Tuning Multiscale Statistical-Flow Hierarchical Clustering for Single-Cell and High-Dimensional Data**

https://github.com/user-attachments/assets/eb591444-1c54-4f03-8ede-07876bb745b8

*FISSURE v0.1.0 — Twenty-five in a crowd (4:49 explainer; [full 1080p60 master MP4](https://github.com/openevidence/fissure/releases/download/v0.4.1/FISSURE_explainer_1080p60.mp4)). Recorded on v0.1.0; v0.13.0 uses the unified local diffusion-memory law in [`METHOD.md`](METHOD.md).*

FISSURE is a zero-tuning-knob replacement for Leiden and Louvain clustering. Instead of optimizing modularity at an arbitrary resolution, it compares how easily probability mass crosses a boundary against how long diffusion takes to forget which side a point came from, using one dimensionless equation at every scale.

## Why FISSURE?

- **Calibrated across depth, Gaussian, heavy-tailed, skewed, and thinning nulls.** FISSURE returns 1/105 open-null false splits (0/30 Poisson depth, 0/30 thinning, 0/8 pure FACS, 0/9 bypass, 0/18 50D skewed, 1/10 smooth manifold) and 15/15 tested skewed/heavy-tailed nulls (10k–200k).
- **Component and weak-bridge isolation.** Each disconnected component's fit matches a standalone fit of its rows (while joint graph connectivity determines components), and 2-vertex-connected scope plus local background isolate 1-edge, 1-midpoint, and 2-edge bridges (`duo_koh` ARI 1.000 vs. standalone).
- **Resolves rare cell types on high-separation benchmarks.** On `rare_extreme_50k` it keeps 100% of the 50k bulk intact while recovering all 5 rare groups (ARI 0.987, rare F1 0.982), finds 26 mouse trachea ionocytes (F1 0.762, 30/30 refits), and reaches 0.965 rare F1 at 0.5% FACS spike-ins.
- **Exact determinism and fast parallel scaling.** Results are bit-identical across repeated runs and random row shuffles, with 1.0000 ARI across tested column shuffles and CPU vs. CUDA GPU, 0.16–0.23 GB VRAM above CUDA context at 1M–10M cells, and online `predict()` at 141k–181k cells/s.

## How it works

1. **Unbiased empirical support and component factorization.** Above 65,536 rows per component, deterministic quadrature compresses points to weighted Voronoi sites while tracking exact Chan–Welford within-site spread $v_i$ for unbiased k-NN distances $\|\mu_i - \mu_j\|^2 + v_i + v_j$. Disconnected components run in parallel over shared memory, byte-identical to serial execution.
2. **Biconnected pilot scope and boundary proposals.** Tarjan 2-vertex-connected blocks scope local widths without dropping contacts. One-step Markov stability (with permutation-equivariant 2-step return initialization) and conditional information refinement propose candidate boundaries.
3. **One unified local merge law.** Adjacent blocks merge whenever diffusion across the cut (with exact DC Schur bypass $\kappa$, local modularity-quotient background, signed directional scale-gradient discount, and 2-state Markov persistence conditioning) is fast relative to mixing time (see [`METHOD.md`](METHOD.md)):

$$
3 \, J \, R \, P^2 \, B \, \kappa \;\ge\; M
$$

4. **Hierarchy and online transfer.** Fitted leaves form a SciPy-compatible `linkage_` tree for `cut(k)`, and `predict()` / `predict_proba()` score unseen queries via closed-neighborhood Shepard interpolation.

### What's new in v0.13.0

- **Zero-OpenMP C++20 CPU core & zero-PyTorch CUDA Driver/PTX GPU backend:** Core installs need only `numpy` and `scipy` (neither `torch` nor `numba` loads on the native path; optional `fissure-cluster[fallback]` keeps the Numba engine). Builds for x86-64 (baseline, AVX2, AVX-512) and ARM64 SIMD give identical labels and trees.
- **Major speed, host-RSS, and GPU-VRAM cuts (same-container paired):** 1.1–6.4× faster on 8-core CPU (1.3–4.1× lower RSS; packer 34.3 → 5.39 s, wide 20.8k×2,000 53.5 → 26.6 s); 2.7–8.1× faster on L4 (6.0–8.4× lower host RSS); 1.1–5.6× faster on H100 (2.1–8.4× lower host RSS; nested 10M 8.57 → 2.39 GB). VRAM above CUDA context drops 0.30 → 0.16–0.23 GB.
- **Quality freeze & zero-copy behaviour:** Exact label and tree match to v0.12.0 across 74/74 open representations, 225/225 planted multi-column categorical tables (blocked QR rank), 0/78 single-category one-hot, and 67/67 CPU == CUDA (110 CUDA / 108 CPU native + 87 fallback tests). Fitted models keep a read-only input reference and raise `ValueError` if mutated in place.
## Installation

```bash
pip install fissure-cluster              # Native C++20 CPU + zero-PyTorch CUDA (NumPy + SciPy)
pip install "fissure-cluster[anndata]"   # + Scanpy / AnnData drop-in wrapper
pip install "fissure-cluster[fallback]"  # + Optional pure-Python/Numba fallback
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

Native v0.13.0 speed and host-memory gains are shown first (same-container alternating pairs). Accuracy and legacy single-shot times in the tables below come from [`benchmarks/final_scorecard.json`](benchmarks/final_scorecard.json) and [`benchmarks/baselines_dev.json`](benchmarks/baselines_dev.json) (bit-exact under v0.13.0); times are `(GPU / CPU)`.

![Null calibration, rare-group recovery and scaling](figures/fig1_null_and_resolution_limit.png)

### Native speed and host memory (v0.13.0 vs. v0.12.0, same-container paired)

| Benchmark | 8-core CPU wall (v0.12 → v0.13) | CPU peak RSS | L4 GPU wall (v0.12 → v0.13) | L4 host RSS | H100 GPU wall (v0.12 → v0.13) | H100 host RSS |
|---|---:|---:|---:|---:|---:|---:|
| PBMC 68k (68k × 50) | 10.97 → 2.77 s (4.0×) | 837 → 329 MB | 19.16 → 3.21 s (6.0×) | 4,385 → 519 MB | 9.40 → 2.13 s (4.4×) | 4,438 → 530 MB |
| MNIST (70k × 50) | 10.99 → 2.91 s (3.8×) | 868 → 338 MB | 19.55 → 4.05 s (4.8×) | 4,444 → 529 MB | 9.31 → 2.47 s (3.8×) | 4,489 → 541 MB |
| C. elegans packer (89k × 50) | 34.28 → 5.39 s (6.4×) | 867 → 369 MB | 61.47 → 9.50 s (6.5×) | 4,401 → 561 MB | 32.69 → 5.87 s (5.6×) | 4,447 → 571 MB |
| Gaussian 68k × 1,152 | 107.6 → 41.9 s (2.6×) | 4,328 → 1,070 MB | 121.3 → 17.9 s (6.8×) | 7,831 → 1,069 MB | 57.4 → 12.9 s (4.4×) | 7,869 → 1,069 MB |
| Wide 20.8k × 2,000 (rank-def.) | 53.5 → 26.6 s (2.0×) | 2,587 → 654 MB | — | — | — | — |
| NMF-20 3k × 2,000 (rank 20, f32) | 9.2 → 9.4 s (1.0×) | 925 → 480 MB | — | — | — | — |
| Low-rank 3k × 2,000 (rank 50, f32) | 9.8 → 8.8 s (1.1×) | 883 → 470 MB | — | — | — | — |
| Low-rank 8k × 2,000 (rank 50, f64) | 20.6 → 7.6 s (2.7×) | 1,346 → 556 MB | — | — | — | — |
| Null 1M × 32 | 25.11 → 15.39 s (1.6×) | 869 → 539 MB | 40.39 → 6.38 s (6.3×) | 4,434 → 735 MB | 14.25 → 3.66 s (3.9×) | 4,470 → 746 MB |
| Null 1M × 50 | 37.93 → 26.31 s (1.4×) | 979 → 745 MB | 57.32 → 7.08 s (8.1×) | 4,474 → 745 MB | — | — |
| Atlas 1M × 32 (20 classes) | 31.48 → 23.56 s (1.3×) | 859 → 552 MB | 70.32 → 26.39 s (2.7×) | 5,683 → 755 MB | 19.87 → 17.69 s (1.1×) | 5,714 → 758 MB |
| Atlas 10M × 32 (20 classes) | — | — | — | — | 89.7 → 79.6 s (1.1×) | 8,513 → 4,080 MB |
| Nested 10M × 32 (24 classes) | — | — | — | — | 94.6 → 86.6 s (1.1×) | 8,567 → 2,389 MB |

### Null calibration (ground truth K = 1)

| Dataset | **FISSURE v0.13.0** (GPU / CPU) | Leiden (1.0) | Louvain | PhenoGraph | HDBSCAN |
|---|---:|---:|---:|---:|---:|
| Isotropic 50D Gaussian (10k) | **1** (1.13s / 1.17s) | 36 | 33 | 16 | 0 (100% noise) |
| Anisotropic 50D Gaussian (10k) | **1** (1.08s / 0.82s) | 10 | 8 | 9 | 0 (100% noise) |
| Heavy-tailed Student-t₄ 50D (10k) | **1** (0.74s / 0.77s) | 9 | 9 | 7 | 0 (100% noise) |
| 3D Swiss roll (15k) | **1** (3.42s / 3.43s) | 53 | 52 | 37 | 2 (8% noise) |
| Smooth trajectory (10k) | **1** (0.55s / 0.66s) | 10 | 10 | 10 | 3 (97% noise) |
| Curved uniform sheet (10k) | **1** (0.69s / 0.81s) | 12 | 10 | 12 | 4 (97% noise) |
| 1M-cell 32D Gaussian (1M) | **1** (3.66s, 0.16 GB VRAM, 746 MB host) | — | — | — | — |

Extended multi-seed null checks:

- Smooth density-gradient trajectories: 191/192 K = 1; steep beta trajectory: 48/48 K = 1; 33 straight-ray nulls (incl. 20:1 Gaussian): 0/33 splits
- Closed 10D ring (2k): 20/20; 5D Cauchy (2k): 20/20; 2D banana (3k): 20/20; paired small-N high-D (N = 225, D = 50): 40/40; constant-density 2k–200k: 30/30; disconnected & 1-edge bridged 2×10k Gaussians: 0/5 each
- Depth & crossed nulls: 0/30 open Poisson depth, 0/30 thinning, 0/20 non-log1p depth, 1/20 depth×thinning, 0/30 skewed×depth, 1/20 heavy-tail×ray (crossed 2/70); discrete lattices 0/70, identity 0/7, grids 0/15, k-of-n 89/432, one-hot 0/72 (cured from 18/72); 30-seed Zeisel log1p: 0/30 unscaled and 0/30 scaled on both 30-seed families (vs. 16–20/30 and 21–25/30 in v0.8.0)
- Skewed and heavy-tailed axes: 15/15 tested 10k–200k nulls K = 1; 0/9 at 40k and 0/18 at 200k (50D); 0/3 `Gamma(0.2)` 400k; 0/27 (vs. 2/27, seeds 7700+) and 1/27 (vs. 0/27, seeds 0+) additional skewed; 1/24 across 64–100D 200k (vs. 6/24 in v0.8.0); 0/10 40k lognormal/t₃; 2/27 unseen out-of-family

### Resolution limit and 3-level hierarchy

| Benchmark | Metric | **FISSURE v0.13.0** (GPU / CPU) | Leiden (res=1.0) | Leiden (res=0.2) | Louvain | HDBSCAN |
|---|---|---:|---:|---:|---:|---:|
| `rare_extreme_50k` (50k giant + five 0.05%–0.2% rare) | K / ARI / rare F1 / giant intact | **K=6, ARI 0.987, rF1 0.982, 100%** (5.09s / 5.90s) | K=11, ARI 0.006, rF1 0.939, 24% | K=6, ARI 0.990, rF1 0.986, 100% | K=13, ARI 0.004 | K=2, ARI -0.001 (71% noise) |
| `multiscale_imbalanced_40k` (200× imbalance, 3 levels) | Leaf / Mid / Super ARI | **1.000 / 1.000 / 1.000** (K=26, 3.35s / 2.54s) | 1.000 (flat) | 1.000 (flat) | 1.000 (flat) | 1.000 (0% noise) |
| `hierarchical_tree_30k` (3 → 12 → 60 nested) | Leaf / Mid / Super ARI | **1.000 / 1.000 / 1.000** (K=60, 1.69s / 1.84s) | 1.000 (flat) | 1.000 (flat) | 1.000 (flat) | 1.000 (0% noise) |

### Real high-dimensional and single-cell atlases

![Real and single-cell benchmarks and runtime scaling](figures/fig2_benchmarks_and_blind_eval.png)

| Dataset (N, true K) | **FISSURE v0.13.0** (GPU / CPU) | Leiden (res=1.0) | Leiden sweep (0.2–5.0) ARI | Louvain | PhenoGraph | HDBSCAN |
|---|---:|---:|---:|---:|---:|---:|
| MNIST digits (70,000, 10) | K=10, ARI 0.918, NMI 0.905 (10.08s / 12.41s) | K=13, ARI 0.850, NMI 0.886 (10.97s) | 0.262–0.905 | ARI 0.785 | — | ARI 0.052 (83% noise) |
| Fashion-MNIST (70,000, 10) | K=8, ARI 0.447, NMI 0.662 (9.75s / 11.81s) | K=23, ARI 0.387, NMI 0.604 (10.31s) | 0.142–0.467 | ARI 0.412 | — | ARI 0.026 (35% noise) |
| Human immune (33,506, 16) | K=39, ARI 0.426, NMI 0.693, rF1 0.727 (3.29s / 4.23s) | K=39, ARI 0.282, NMI 0.639 (5.01s) | 0.168–0.386 | ARI 0.298 | ARI 0.318 (18.5s) | ARI 0.269 (36% noise) |
| Human heart (60,668, 66) | K=35, ARI 0.250, NMI 0.574, rF1 0.217 (7.33s / 8.42s) | K=43, ARI 0.081, NMI 0.563 (8.31s) | 0.039–0.252 | ARI 0.082 | — | ARI 0.577 (28% noise) |
| Hydra atlas (22,707, 38) | K=29, ARI 0.640, NMI 0.835, rF1 0.563 (3.20s / 3.51s) | K=37, ARI 0.611, NMI 0.823 (3.01s) | 0.367–0.617 | ARI 0.621 | ARI 0.611 (13.7s) | ARI 0.134 (52% noise) |
| Human pancreas † (16,382, 14) | K=26, ARI 0.435, NMI 0.705, rF1 0.420 (1.29s / 1.45s) | K=31, ARI 0.296, NMI 0.665 (3.17s) | 0.158–0.411 | ARI 0.316 | ARI 0.314 (9.4s) | ARI 0.111 (43% noise) |
| Human lung † (32,472, 17) | K=33, ARI 0.477, NMI 0.718, rF1 0.804 (4.13s / 4.51s) | K=41, ARI 0.427, NMI 0.734 (4.48s) | 0.224–0.484 | ARI 0.416 | ARI 0.387 (18.1s) | ARI 0.214 (40% noise) |
| PBMC 3k † (2,638, 8) | K=8, ARI 0.938, NMI 0.919, rF1 0.929 (0.14s / 0.16s) | K=8, ARI 0.928, NMI 0.901, rF1 0.929 (0.36s) | 0.141–0.928 | ARI 0.914 | ARI 0.937 (3.3s) | ARI 0.000 (100% noise) |
| Paul15 myeloid † (2,730, 19) | K=5, ARI 0.228, NMI 0.498, rF1 0.022 (0.19s / 0.21s) | K=10, ARI 0.365, NMI 0.577 (0.39s) | 0.169–0.365 | ARI 0.335 | ARI 0.340 (4.3s) | ARI 0.238 (24% noise) |

† Fixed validation sets held out during v0.1.0 design (9-dataset mean ARI 0.529). External sets: mouse trachea GSE103354 (7,193 cells, 26 ionocytes): K = 7, ARI 0.812, ionocyte F1 0.762 (30/30 refits), tuft F1 0.881, neuroendocrine F1 0.843. C. elegans embryogenesis (`packer2019`, 89,701 / 54,649 named): all-cell ARI 0.345 / named ARI 0.568; 10 additional atlases mean ARI 0.491.

### Megascale and online prediction (H100 GPU, FISSURE v0.13.0)

| Task | Result | Time | Memory |
|---|---|---:|---:|
| 1,000,000 × 32, 20 disconnected classes incl. 0.05% rare | K = 20, ARI 1.000, rare F1 1.000 (8/8 seeds); 3/3 runs bit-identical | 17.69 s | 0.22 GB VRAM |
| 10,000,000 × 32, 20 disconnected classes incl. 0.05% rare | K = 20, ARI 1.000, rare F1 1.000 | 79.58 s | 0.16 GB VRAM |
| 10,000,000 × 32, 20 disconnected organs w/ 24 nested subtypes (0.005% rare) | K = 23, macro-F1 0.961, 0.005% rare F1 0.927, 18/18 homogeneous intact | 86.6 s | 0.16 GB VRAM |
| `predict()` on MNIST, 11,211 unseen cells | 140,598 cells/s; test ARI 0.953; OOD AUROC 0.949 | 0.080 s | — |
| `predict()` on Hydra, 4,348 unseen cells | 180,536 cells/s; test ARI 0.479; OOD AUROC 0.964 | 0.024 s | — |

## Known limitations (v0.13.0)

- **Rare populations at 0.2%:** On 10x FACS spike-ins (10,000 bulk plus 20 CD19 B and 20 CD56 NK), FISSURE now recovers K = 4 (rare F1 0.273 vs. 0.005 in v0.11.0; CD19 B rescued while CD56 NK stays merged), lifting 5-set open `<1%` mean rare F1 to 0.423 (0.5% stays 0.965). On `davie2018_drosophila_57k`, ARI is 0.159 (K = 59 vs. 116).
- **Pure-monocyte depth nulls & recipe sensitivity:** Using the 2,000-HVG log1p Scanpy recipe, CD14 monocyte Poisson redraws give 0/30 splits (0/30 scaled; 1/12 fresh unscaled; 0/240 on 4 other FACS types); all-gene target-10k log1p can split off the ~5% high-depth tail (bimodal sorted depth), and raw-count (13/30) or binary PCA (28/30) still split.
- **Extreme depth ramps and shuffled marginals:** Top-variance 10× Zeisel ramps stay 0/10 (0/10 Zhengmix4eq) and Scanpy HVG 10× Zeisel ramps drop 5/10 → 1/10 (fresh 15/30 → 2/30), though a few scaled HVG draws still split. Column-shuffled gene marginals (see [`METHOD.md`](METHOD.md)) split Zeisel from 5k (5/5 at 5k–35k, 2/2 at 200k) and PBMC68k from 35k (0/5 at 5k–10k, 5/5 at 35k, 2/2 at 200k).
- **Bridge chains, tiny blobs, and intermediate offsets:** 1-edge, 1-midpoint, and 2-edge bridges isolate cleanly, whereas a chain of 4+ bridge cells between distant organs collapses `duo_koh`, 5–14 cell blobs merge, and dense 2–10 SD connected offsets stay at 0.06–0.56 ARI.
- **Continuous manifolds, cones, and extreme tails:** 1 of 10 smooth 50D trajectory nulls splits (seed 5003; 191/192 and 48/48 multi-seed), 2 of 27 unseen out-of-family draws split via 2-singleton tails (`pareto(3)` 70k and `t(3.5)` 150k), and two-cluster exponential cones resolve 547/1,000 (vs. 462/1,000 in v0.10.0).
- **Novelty detection, smooth continua, and batches:** On Zhengmix8eq leave-2-out pairs, `predict_proba()` mean OOD AUROC is 0.785 (0.998 on B/CD14 vs. 0.657–0.666 on overlapping T-cell pairs). Smooth continua under-split (`paul15` ARI 0.228 vs. Leiden 0.365), and unintegrated donor batch shifts require integration first.
- **Sparse k-of-n and low-D log1p counts:** Single-category one-hot splits (18/72 → 0/72) and SplitMix64 hash sensitivity (12.4% → 0.0%) are eliminated by exact comonotone tie-shell averaging. Independent multi-column one-hot tables (tie-order label diffs vs. v0.12.0), sparse k-of-n rows (89/432 across 72 shapes; dense 18-shape subset 1/108), and 8D `log1p(Poisson(1.2))` still split.
- **Packed capacity above 65,536 rows:** Deterministic quadrature compresses components above 65,536 rows into 65,536 sites (float32 Voronoi rounding flips 1/35 orthogonal rotations on `pbmc68k`; 100% invariant on unpacked sets). Exact point masses with zero scatter collapse to one group.
- **Native memory, zero-copy input & fallback helper:** The default native backend runs multi-component fits on zero-fork threads with zero `/dev/shm` (2.38–4.08 GB host RSS, 0.16 GB VRAM above context at 10M cells), keeps a read-only reference to `X` (`predict()` raises `ValueError` if `X` is mutated in place). `FISSURE_BACKEND=python` uses the optional Numba fallback.
- **Factorized/multi-scale low-rank wide tables & single-point GPU queries:** Factorized (NMF), duplicated-column, or 10⁴-scale float32 low-rank wide tables can run 1.3–2.5× slower than v0.12.0 (at 1.6–2.3× lower RSS), and 1-row L4 `predict()` calls carry higher per-call overhead (~43 vs. 14 ms).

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
| Local background & radial rate | Q_mod L_W⁺ weights hᵤ = 1/(1 + η), Q₀ excess, factor 3 in Khintchine Gabriel gap | Localizes origin, witness count wᵢ = exp(−zᵢ), radial scatter, and small-N/rare witness |
| Scale-gradient residualization | min(S₀, S_adj)/(1 + s_A + s_B), s_b = ½ rank exp(−2 max(0, F − F₀)) G_b f_b | 1D Gaussian-split excess overlap scale residualization (F₀ = 2/(π−2)) |
| Two-state persistence | λ_persist = 1 − W_AB / m_AB | Conditions chart resistance odds against pure anti-communities |
| Unbiased Voronoi spread | ‖μᵢ − μⱼ‖² + vᵢ + vⱼ above 65,536 sites | Chan–Welford within-site spread in k-NN ranking |
| Packed graph & tiling | 65,536 sites/comp, 256 seeds, 32/2/128 MiB tiles | Hardware scaling only; 15 s pool handshake timeout, `sys.frozen` skip |

</details>

## License and citation

Released under the [MIT License](LICENSE). See [`CITATION.cff`](CITATION.cff) for citation metadata.
