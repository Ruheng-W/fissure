# FISSURE (v0.14.0)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF%20(v0.1.0%20preprint)-b31b1b.svg)](paper/FISSURE.pdf) [![Method](https://img.shields.io/badge/Method-v0.14.0%20derivation-2f5597.svg)](METHOD.md)

**Zero-Tuning Multiscale Statistical-Flow Hierarchical Clustering for Single-Cell and High-Dimensional Data**

https://github.com/user-attachments/assets/eb591444-1c54-4f03-8ede-07876bb745b8

*FISSURE v0.1.0 — Twenty-five in a crowd (4:49 explainer; [full 1080p60 master MP4](https://github.com/openevidence/fissure/releases/download/v0.4.1/FISSURE_explainer_1080p60.mp4)). Recorded on v0.1.0; v0.14.0 uses the unified local diffusion-memory law in [`METHOD.md`](METHOD.md).*

FISSURE is a zero-tuning-knob replacement for Leiden and Louvain clustering. Instead of optimizing modularity at an arbitrary resolution, it compares how easily probability mass crosses a boundary against how long diffusion takes to forget which side a point came from, using one dimensionless equation at every scale.

## Why FISSURE?

- **Calibrated across depth, Gaussian, heavy-tailed, skewed, and thinning nulls.** FISSURE returns 1/105 open-null false splits (0/30 Poisson depth, 0/30 thinning, 0/8 pure FACS, 0/9 bypass, 0/18 50D skewed, 1/10 smooth manifold) and 15/15 tested skewed/heavy-tailed nulls (10k–200k).
- **Component and weak-bridge isolation.** Each disconnected component's fit matches a standalone fit of its rows (while joint graph connectivity determines components), and 2-vertex-connected scope plus local background isolate 1-edge, 1-midpoint, and 2-edge bridges (`duo_koh` ARI 1.000 vs. standalone).
- **Resolves rare cell types on high-separation benchmarks.** On `rare_extreme_50k` it keeps 100% of the 50k bulk intact while recovering all 5 rare groups (ARI 0.987, rare F1 0.982), finds 26 mouse trachea ionocytes (F1 0.762, 30/30 refits), and reaches 0.965 rare F1 at 0.5% FACS spike-ins.
- **Exact determinism and fast parallel scaling.** Results are bit-identical across repeated runs and random row shuffles, with 1.0000 ARI across tested column shuffles and CPU vs. CUDA GPU, 0.15–0.21 GB VRAM above CUDA context at 1M–10M cells, and online `predict()` at 44k–86k cells/s on L4.

## How it works

1. **Unbiased empirical support and component factorization.** Above 65,536 rows per component, deterministic quadrature compresses points to weighted Voronoi sites while tracking exact Chan–Welford within-site spread $v_i$ for unbiased k-NN distances $\|\mu_i - \mu_j\|^2 + v_i + v_j$. Disconnected components run in parallel over shared memory, byte-identical to serial execution.
2. **Biconnected pilot scope and boundary proposals.** Tarjan 2-vertex-connected blocks scope local widths without dropping contacts. One-step Markov stability (with permutation-equivariant 2-step return initialization) and conditional information refinement propose candidate boundaries.
3. **One unified local merge law.** Adjacent blocks merge whenever diffusion across the cut (with exact DC Schur bypass $\kappa$, local modularity-quotient background, Khintchine unimodal spread bound, variance-deficit energy, and home-face diffusion bypass) is fast relative to mixing time (see [`METHOD.md`](METHOD.md)):

$$
3 \, J \, R \, P^2 \, B \, \kappa \;\ge\; M
$$

4. **Hierarchy and online transfer.** Fitted leaves form a SciPy-compatible `linkage_` tree for `cut(k)`, and `predict()` / `predict_proba()` score unseen queries via closed-neighborhood Shepard interpolation.

### What's new in v0.14.0

- **Khintchine unimodal spread bound (`_one_mode`) & retired rate `2.0`:** Retires the empirical scale-discount rate `2.0` and two-state persistence conditioning, replacing them with Khintchine's exact unimodal bound, variance-deficit energy (`lack`), and home-face diffusion bypass while keeping localized background origin and Haar-variance noise shrinkage.
- **Broad accuracy gains:** `Open17` rises on all four metrics (ARI 0.749 → 0.754, NMI 0.793 → 0.794, macro-F1 0.768 → 0.769, rare F1 0.423 → 0.427; *Drosophila* 57k +9.3 pp). 8 of 9 README atlases improve or match (mean 0.529 → 0.533; pancreas −0.0002), `packer2019` named ARI jumps 0.568 → 0.752, 10 external atlases hit 0.510, and Hydra online ARI rises 0.479 → 0.578.
- **Cones, discrete nulls, rare cells, and bridges:** 1,000 exponential cones rise 547 → 771, sparse `k-of-n` drops 92 → 35 of 432 via variance-deficit energy (`lack`), and shuffled PBMC 68k 35k drops 5/5 → 0/5 while keeping 40/40 rare 20-in-10k detection (0.975 rare F1) and 3/3 `duo_koh` bridges at 1.000.
- **Faster wide CPU & leaner host RSS:** Blocked QR with a scale-normalized implicit QL test speeds up wide rank-deficient CPU fits 1.8–4.5× over `v0.13.0` (NMF-20 12.1 → 2.7 s, varied-scale 10.7 → 2.8 s, 20k×2,000 22.2 → 12.0 s), and lazy SciPy lowers host RSS 1.1–1.9×.
- **10M H100 speedup & 100M single-L4:** On H100, 10M-row fits drop 80.6–83.6 s → 57.1–57.5 s (1.4–1.5×) at 0.15 GB VRAM above context; a scale-invariant CG floor lets 100M × 50 (40 classes) finish on one 24 GB L4 GPU (ARI 1.000, 0.16 GB VRAM, 22.6 GB RSS).
- **Platform & fallback fixes:** Restores `.dylib`/`.dll`/`.so` loading on macOS/Windows and fixes compiler-less fallback import in `fissure.tl`.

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

## Benchmarks (zero tuning, paired L4 GPU and 8-core CPU; H100 for 10M)

Paired `v0.13.0 → v0.14.0` timings run in alternating fresh subprocesses (3 repeats each, reporting means). Accuracy and paired `(L4 GPU / 8-core CPU)` times below come from [`benchmarks/final_scorecard.json`](benchmarks/final_scorecard.json) and [`benchmarks/baselines_dev.json`](benchmarks/baselines_dev.json).

![Null calibration, rare-group recovery and scaling](figures/fig1_null_and_resolution_limit.png)

*Figure 1 (measured on v0.12.0; current v0.14.0 paired scores and faster native L4/H100/CPU timings are in the tables below).*

### Native speed and host memory (v0.14.0 vs. v0.13.0, same-container paired)

| Benchmark | 8-core CPU wall (v0.13 → v0.14) | CPU peak RSS | L4 GPU wall (v0.13 → v0.14) | L4 host RSS | H100 GPU wall (v0.13 → v0.14) | H100 host RSS |
|---|---:|---:|---:|---:|---:|---:|
| PBMC 68k (68k × 50) | 2.78 → 2.65 s (1.05×) | 334 → 234 MB | 3.23 → 3.01 s (1.07×) | 599 → 496 MB | 2.10 → 2.02 s (1.04×) | 531 → 425 MB |
| MNIST (70k × 50) | 2.79 → 3.06 s (0.91×) | 343 → 244 MB | 3.97 → 3.17 s (1.25×) | 609 → 504 MB | 2.48 → 2.16 s (1.15×) | 541 → 435 MB |
| C. elegans packer (89k × 50) | 4.82 → 9.09 s (0.53×) | 376 → 268 MB | 9.41 → 24.62 s (0.38×) | 632 → 527 MB | 6.00 → 15.60 s (0.38×) | 571 → 465 MB |
| Gaussian 68k × 1,152 | 38.0 → 37.3 s (1.02×) | 1,075 → 965 MB | 18.8 → 18.1 s (1.04×) | 1,069 → 963 MB | 13.9 → 13.4 s (1.04×) | 1,069 → 963 MB |
| Wide 20.8k × 2,000 (rank-def.) | 22.2 → 12.0 s (1.84×) | 654 → 544 MB | — | — | — | — |
| NMF-20 3k × 2,000 (rank 20, f32) | 12.1 → 2.7 s (4.49×) | 486 → 277 MB | — | — | — | — |
| Varied-scale 3k × 2,000 (r50, f32) | 10.7 → 2.8 s (3.86×) | 574 → 318 MB | — | — | — | — |
| Duplicated-gene 8.8k × 2,000 (f32) | 22.0 → 9.9 s (2.23×) | 635 → 498 MB | — | — | — | — |
| Low-rank 8k × 2,000 (rank 50, f64) | 7.7 → 3.0 s (2.54×) | 572 → 360 MB | — | — | — | — |
| Null 1M × 32 | 14.92 → 15.71 s (0.95×) | 545 → 434 MB | 6.45 → 6.20 s (1.04×) | 735 → 630 MB | 3.99 → 3.77 s (1.09×) | 746 → 639 MB |
| Null 1M × 50 | 22.22 → 22.10 s (1.01×) | 751 → 640 MB | 7.94 → 7.25 s (1.09×) | 745 → 641 MB | — | — |
| Atlas 1M × 32 (20 classes) | 20.87 → 20.27 s (1.03×) | 547 → 444 MB | 26.73 → 24.01 s (1.11×) | 755 → 650 MB | 17.91 → 15.87 s (1.13×) | 758 → 654 MB |
| Atlas 10M × 32 (20 classes) | — | — | — | — | 83.6 → 57.1 s (1.47×) | 4,036 → 3,932 MB |
| Nested 10M × 32 (24 classes) | — | — | — | — | 80.6 → 57.5 s (1.40×) | 2,386 → 2,372 MB |
| Atlas 100M × 50 (40 classes) | — | — | 1,446 s (ARI 1.000, K=40) | 22.6 GB (0.16 GB VRAM) | — | — |

### Null calibration (ground truth K = 1)

| Dataset | **FISSURE v0.14.0** (GPU / CPU) | Leiden (1.0) | Louvain | PhenoGraph | HDBSCAN |
|---|---:|---:|---:|---:|---:|
| Isotropic 50D Gaussian (10k) | **1** (0.65s / 0.23s) | 36 | 33 | 16 | 0 (100% noise) |
| Anisotropic 50D Gaussian (10k) | **1** (0.63s / 0.20s) | 10 | 8 | 9 | 0 (100% noise) |
| Heavy-tailed Student-t₄ 50D (10k) | **1** (0.57s / 0.47s) | 9 | 9 | 7 | 0 (100% noise) |
| 3D Swiss roll (15k) | **1** (1.41s / 0.50s) | 53 | 52 | 37 | 2 (8% noise) |
| Smooth trajectory (10k) | **1** (0.52s / 0.16s) | 10 | 10 | 10 | 3 (97% noise) |
| Curved uniform sheet (10k) | **1** (0.54s / 0.17s) | 12 | 10 | 12 | 4 (97% noise) |
| 1M-cell 32D Gaussian (1M) | **1** (3.77s, 0.15 GB VRAM, 639 MB host) | — | — | — | — |

Extended multi-seed null checks:

- Smooth density-gradient trajectories: 191/192 K = 1; steep beta trajectory: 48/48 K = 1; 33 straight-ray nulls (incl. 20:1 Gaussian): 0/33 splits
- Closed 10D ring (2k): 20/20; 5D Cauchy (2k): 20/20; 2D banana (3k): 20/20; paired small-N high-D (N = 225, D = 50): 40/40; constant-density 2k–200k: 30/30; disconnected & 1-edge bridged 2×10k Gaussians: 0/5 each
- Depth & crossed nulls: 0/30 open Poisson depth, 0/30 thinning, 0/20 non-log1p depth, 0/20 depth×thinning, 0/30 skewed×depth, 1/20 heavy-tail×ray (crossed 1/70); discrete lattices 0/70, identity 0/7, grids 0/15, k-of-n 35/432, one-hot 0/72 (cured from 18/72); 30-seed Zeisel log1p: 0/30 unscaled and 0/30 scaled on both 30-seed families (vs. 16–20/30 and 21–25/30 in v0.8.0)
- Skewed and heavy-tailed axes: 15/15 tested 10k–200k nulls K = 1; 0/9 at 40k and 0/18 at 200k (50D); 0/3 `Gamma(0.2)` 400k; 1/27 (vs. 1/27 in v0.13.0, seeds 7700+) and 2/27 (vs. 2/27, seeds 0+) additional skewed; 0/24 across 64–100D 200k (vs. 3/24 in v0.13.0); 0/10 40k lognormal/t₃; 3/27 unseen out-of-family.

### Resolution limit and 3-level hierarchy

| Benchmark | Metric | **FISSURE v0.14.0** (GPU / CPU) | Leiden (res=1.0) | Leiden (res=0.2) | Louvain | HDBSCAN |
|---|---|---:|---:|---:|---:|---:|
| `rare_extreme_50k` (50k giant + five 0.05%–0.2% rare) | K / ARI / rare F1 / giant intact | **K=6, ARI 0.987, rF1 0.982, 100%** (1.88s / 1.69s) | K=11, ARI 0.006, rF1 0.939, 24% | K=6, ARI 0.990, rF1 0.986, 100% | K=13, ARI 0.004 | K=2, ARI -0.001 (71% noise) |
| `multiscale_imbalanced_40k` (200× imbalance, 3 levels) | Leaf / Mid / Super ARI | **1.000 / 1.000 / 1.000** (K=26, 1.92s / 1.50s) | 1.000 (flat) | 1.000 (flat) | 1.000 (flat) | 1.000 (0% noise) |
| `hierarchical_tree_30k` (3 → 12 → 60 nested) | Leaf / Mid / Super ARI | **1.000 / 1.000 / 1.000** (K=60, 2.31s / 1.35s) | 1.000 (flat) | 1.000 (flat) | 1.000 (flat) | 1.000 (0% noise) |

### Real high-dimensional and single-cell atlases

![Real and single-cell benchmarks and runtime scaling](figures/fig2_benchmarks_and_blind_eval.png)

*Figure 2 (measured on v0.12.0; current v0.14.0 atlas scores—including Fashion-MNIST 0.468, Lung 0.484, Heart 0.256, Hydra 0.645—and native L4/CPU timings are in the tables below).*

| Dataset (N, true K) | **FISSURE v0.14.0** (GPU / CPU) | Leiden (res=1.0) | Leiden sweep (0.2–5.0) ARI | Louvain | PhenoGraph | HDBSCAN |
|---|---:|---:|---:|---:|---:|---:|
| MNIST digits (70,000, 10) | K=10, ARI 0.918, NMI 0.905 (3.49s / 3.09s) | K=13, ARI 0.850, NMI 0.886 (10.97s) | 0.262–0.905 | ARI 0.785 | — | ARI 0.052 (83% noise) |
| Fashion-MNIST (70,000, 10) | K=9, ARI 0.468, NMI 0.665 (5.26s / 2.35s) | K=23, ARI 0.387, NMI 0.604 (10.31s) | 0.142–0.467 | ARI 0.412 | — | ARI 0.026 (35% noise) |
| Human immune (33,506, 16) | K=39, ARI 0.426, NMI 0.693, rF1 0.727 (2.03s / 1.01s) | K=39, ARI 0.282, NMI 0.639 (5.01s) | 0.168–0.386 | ARI 0.298 | ARI 0.318 (18.5s) | ARI 0.269 (36% noise) |
| Human heart (60,668, 66) | K=37, ARI 0.256, NMI 0.586, rF1 0.253 (7.67s / 2.96s) | K=43, ARI 0.081, NMI 0.563 (8.31s) | 0.039–0.252 | ARI 0.082 | — | ARI 0.577 (28% noise) |
| Hydra atlas (22,707, 38) | K=30, ARI 0.645, NMI 0.839, rF1 0.563 (1.45s / 0.59s) | K=37, ARI 0.611, NMI 0.823 (3.01s) | 0.367–0.617 | ARI 0.621 | ARI 0.611 (13.7s) | ARI 0.134 (52% noise) |
| Human pancreas † (16,382, 14) | K=26, ARI 0.435, NMI 0.704, rF1 0.420 (0.87s / 0.32s) | K=31, ARI 0.296, NMI 0.665 (3.17s) | 0.158–0.411 | ARI 0.316 | ARI 0.314 (9.4s) | ARI 0.111 (43% noise) |
| Human lung † (32,472, 17) | K=36, ARI 0.484, NMI 0.726, rF1 0.804 (3.46s / 1.17s) | K=41, ARI 0.427, NMI 0.734 (4.48s) | 0.224–0.484 | ARI 0.416 | ARI 0.387 (18.1s) | ARI 0.214 (40% noise) |
| PBMC 3k † (2,638, 8) | K=8, ARI 0.938, NMI 0.919, rF1 0.929 (0.27s / 0.05s) | K=8, ARI 0.928, NMI 0.901, rF1 0.929 (0.36s) | 0.141–0.928 | ARI 0.914 | ARI 0.937 (3.3s) | ARI 0.000 (100% noise) |
| Paul15 myeloid † (2,730, 19) | K=6, ARI 0.231, NMI 0.510, rF1 0.022 (0.29s / 0.06s) | K=10, ARI 0.365, NMI 0.577 (0.39s) | 0.169–0.365 | ARI 0.335 | ARI 0.340 (4.3s) | ARI 0.238 (24% noise) |

† Fixed validation sets held out during v0.1.0 design (9-dataset mean ARI 0.533). External sets: mouse trachea GSE103354 (7,193 cells, 26 ionocytes): K = 7, ARI 0.812, ionocyte F1 0.762 (30/30 refits), tuft F1 0.881, neuroendocrine F1 0.843. C. elegans embryogenesis (`packer2019`, 89,701 / 54,649 named): all-cell ARI 0.330 / named ARI 0.752; 10 additional atlases mean ARI 0.510.

### Megascale (H100 GPU) and online prediction (L4 GPU, FISSURE v0.14.0)

| Task | Result | Time | Memory |
|---|---|---:|---:|
| 1,000,000 × 32, 20 disconnected classes incl. 0.05% rare | K = 20, ARI 1.000, rare F1 1.000 (8/8 seeds); 3/3 runs bit-identical | 15.87 s | 0.21 GB VRAM |
| 10,000,000 × 32, 20 disconnected classes incl. 0.05% rare | K = 20, ARI 1.000, rare F1 1.000 | 57.07 s | 0.15 GB VRAM |
| 10,000,000 × 32, 20 disconnected organs w/ 24 nested subtypes (0.005% rare) | K = 23, macro-F1 0.961, 0.005% rare F1 0.927, 18/18 homogeneous intact | 57.5 s | 0.15 GB VRAM |
| `predict()` on MNIST, 11,211 unseen cells | 86,157 cells/s; test ARI 0.953; OOD AUROC 0.949 | 0.130 s | — |
| `predict()` on Hydra, 4,348 unseen cells | 43,687 cells/s; test ARI 0.578; OOD AUROC 0.964 | 0.100 s | — |

## Known limitations (v0.14.0)

- **High-K atlas late-stage wall time:** Home-face diffusion is slower than `v0.13.0` on dense atlases (`packer2019`: 4.9 → 9.1 s CPU, 9.3 → 24.6 s L4, 6.0 → 15.6 s H100; `heart`: 1.8 → 3.0 s CPU, 3.8 → 7.7 s L4; `human_lung`: 2.3 → 3.5 s L4; `gastrulation_full`: 3.0 → 7.8 s CPU; `davie`: 3.8 → 7.1 s CPU).
- **Per-dataset accuracy trades:** `zeisel2015_cortex` drops 0.728 → 0.710 ARI (K=13 → 14), and `packer2019` all-cell ARI drops 0.345 → 0.330 while named-cell ARI rises 0.568 → 0.752.
- **Discrete and unscaled depth nulls:** Multi-column categorical one-hot tables (`multi_onehot_144`: 74/144 vs. 42/144 in `v0.13.0`), unscaled Scanpy-HVG Poisson CD14 draws (2/30 and 1/30 vs. 0/30 on two 30-seed suites; scaled CD14 remains 0/30 and Zeisel 0/30), and extreme heavy-tail OOF nulls (`unseen_oof_27`: 3/27 vs. 2/27) remain open targets, while sparse `k-of-n` drops 2.6× (92 → 35 of 432).
- **Human heart subsample stability:** Full-dataset human heart ARI rises 0.250 → 0.256, but median ARI across 99% subsamples drops 0.245 → 0.164 (0 collapses); fly-brain and Fashion-MNIST gains hold under 99% subsampling.
- **Single-row GPU `predict()` latency & open sensitive constants:** 1-row GPU `predict()` carries ~43 ms fixed transfer overhead. Empirical rate `2.0` is retired; six dimensionless factors remain sensitive under 0.5×/2× sweeps (both `0.5 * rank` factors, merge factor `3`, innovation `0.5`, prior `0.25`, and noise `0.5`).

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
| Unimodal spread & variance deficit | Khintchine `_one_mode` bound (r²/3 lighter, r²ρ(1+3s)/(3(1+s)³) heavier), `lack`, home-face bypass | Exact unimodal excess distance (rate `2.0` retired; 6 sensitive factors kept on open list) |
| Unbiased Voronoi spread | ‖μᵢ − μⱼ‖² + vᵢ + vⱼ above 65,536 sites | Chan–Welford within-site spread in k-NN ranking |
| Packed graph & tiling | 65,536 sites/comp, 256 seeds, 32/2/128 MiB tiles | Hardware scaling only; 15 s pool handshake timeout, `sys.frozen` skip |

</details>

## License and citation

Released under the [MIT License](LICENSE). See [`CITATION.cff`](CITATION.cff) for citation metadata.
