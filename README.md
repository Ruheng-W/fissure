# FISSURE (v0.4.1)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF%20(v0.1.0%20preprint)-b31b1b.svg)](paper/FISSURE.pdf)

**Zero-Tuning Multiscale Statistical-Flow Hierarchical Clustering for Single-Cell and High-Dimensional Data**

https://github.com/user-attachments/assets/eb591444-1c54-4f03-8ede-07876bb745b8

*FISSURE v0.1.0 — Twenty-five in a crowd (4:49 explainer; [full 1080p60 master MP4](https://github.com/openevidence/fissure/releases/download/v0.4.1/FISSURE_explainer_1080p60.mp4)).*


FISSURE is a zero-tuning-knob replacement for Leiden and Louvain clustering. Instead of optimizing a flat modularity objective with an arbitrary, hand-tuned `resolution` scalar, FISSURE constructs a complete deterministic bottom-up binary hierarchy via reciprocal-best-neighbor symmetric normalized conductance on a canonical local-shell affinity graph, and certifies every candidate cluster merge on a held-out sample split using one unified exact finite-sample 3-interval binomial unimodality test.

### What's New in v0.4.1 (All-Scale Permutation Invariance & Hardening)
- **Exact row-permutation invariance above `N = 150k` (`src/fissure/_core.py`):** Applies `canonical_row_order(Xc)` before Voronoi micro-quantization seeding so megascale clustering (`N > 150,000`) is strictly bit-identical under arbitrary input row shuffles (verified on 250k upsampled Hydra: `inter-order ARI = 1.000000`, bit-exact across label-sorted and random orders; `10M` runs in `52.1 s`, `4.32 GB VRAM`).
- **Numerical & test hardening (`src/fissure/_stats.py`, `tests/test_fissure.py`):** Floored the Woodbury dual shrinkage at `lam_eff = max(lam, 1e-9)` when `n < D` so wide matrices never fall back to a singular $D \times D$ linear solve, added a bridged-10D Issue #1 regression test, and documented `10×` 99%-subsample stability medians alongside all v0.4.0 zero-creep properties (zero changes to `N <= 150k` clustering behavior).

### What's New in v0.4.0 (Full Architectural De-Creep & Canonicalization)
- **One unified, size-invariant, fallback-free statistical certification law (`src/fissure/_core.py`, `_stats.py`):** Removed the entire v0.1–v0.3 multi-tier decision wrapper—no collar size/conductance switches (`> k_g^2`, `phi >= 0.001`, `2-hop <= 6*k_g^2`), no `20%` concentric veto, no `[20, 3000]` arc-length size window, no separate rare-cluster rescue path (`Key 2` & 12 hand-assembled null balls), no Dümbgen–Walther Monte Carlo lookup table or `m <= 44` cliff, no `ranked[:3]` pair cap or early exit, no `N < 16` hard abstention, and no `D >= 3` Stage-2 dimension hole. Every candidate merge of every size and dimension is certified on a spatially independent SplitMix32 50/50 split by one exact finite-sample $S_1$-frozen 3-interval binomial valley test along both the closed-form Schäfer–Strimmer Fisher axis (with exact Woodbury $O(n^2 D + n^3)$ dual solve when $n < D$, cutting `150 × 10,000` runtime from `54.5 s` to `0.30 s`) and the fallback-free symmetric quartile central-tube Fiedler polyline arc-length coordinate ($r_{\text{thr}} = \max(q_{0.25}(r_A), q_{0.25}(r_B))$, exact analytically deflated `eigsh`, `tol=1e-6`).
- **Fixes community Issues #1 & #2 and exact threshold-free flow tree (`src/fissure/_graph.py`, `_stats.py`):** Analytical orthogonal deflation of the trivial eigenvector $u_1 = \sqrt{\deg}/\|\sqrt{\deg}\|$ prevents ARPACK from skipping $\lambda_1 = 0$ on SciPy $\ge 1.15$ (Issue #2), and removing the seam collar and span-inflation step recovers `50/50` (`100%`) of bridged 10D bimodal mixtures across distances `6–14` with `20%–30%` uniform bridges (Issue #1). Replacing the `>= 0.40` / `max_super=512` contraction ladder with an exact reciprocal-best-neighbor binary hierarchy eliminates Stage 2 while achieving **`1.0000` exact GPU/CPU parity on all 18 of 18 benchmarks**.
- **Calibration, single-cell atlas highs, and online transfer:** On the published `benchmarks/run_benchmarks.py` 50D/3D curved-null generators, FISSURE v0.4.0 achieves **`11/12`** (`23/24` fresh) on 3D Swiss Roll (`15k`) and **`12/12`** (`24/24` fresh) on Smooth Trajectory (`10k`), alongside **`20/20`** on 5D Cauchy (`2k`), **`10/10`** on 5D Cauchy (`10k`), **`20/20`** on 2D Banana (`3k`), **`8/8`** on extended skewed/discrete/heavy-tail nulls, and **`10/10`** bimodal power across 2D (`8σ`), 3D (`8σ`), 10D (`8σ`), and 50D (`5σ`). On real scRNA-seq, `human_pancreas` reached ARI **`0.392`** and `human_lung` reached ARI **`0.419`** (`NMI 0.711`), both improving over v0.1–v0.3, while online `mnist_70k` transfer rose to **`0.927`** (`NMI 0.928`).
- **Transparent benchmark tradeoffs from removing heuristics:** Removing the bespoke rare-cluster rescue path and multi-tier collar switches honestly reduced recall on `< 0.2%` extreme-minority populations (`rare_extreme_50k` keeps `100%` of the 50k giant intact at `K = 1` instead of separating the five `0.05%–0.2%` groups; `multiscale_imbalanced_40k` `K=26 -> 23`, leaf ARI `0.997`, rF1 `0.761`; `atlas_10M` recovers `19/20` classes at `ARI 0.9994`; `pbmc3k` returns `K = 2`, ARI `0.355`, rF1 `0.938 -> 0.043`; `immune_33k` rF1 `0.749 -> 0.402`; `human_pancreas` rF1 `0.425 -> 0.044`), lowered ARI on `mnist_70k` (`0.869 -> 0.798`), `fmnist_70k` (`0.492 -> 0.419`), `hydra_22k` (`0.611 -> 0.354`), `immune_33k` (`0.358 -> 0.340`), `heart_60k` (`0.123 -> 0.106`), and `paul15` (`0.236 -> 0.134`), reduced multi-seed pass rate on the published 50D curved saddle sheet (`8/12` on seeds `100..111`, `12/24` fresh vs v0.3.0's `12/12`), splits closed 1D loops (`Ring S^1` `0/5`), and increased single-run GPU times on 30k–70k datasets (~`1.5×–4.9×` due to exact `tol=1e-6` deflated Fiedler solves across all candidate merges).

---

## Why FISSURE?

Standard graph clustering methods suffer from four structural pathologies:
1. **Unimodal hallucination:** Leiden, Louvain, and PhenoGraph all hallucinate `7–53` spurious clusters on unimodal Gaussian, Student-$t$, and smooth curved manifold nulls (and HDBSCAN drops up to `100%` of points as noise).
2. **Resolution limit:** Flat modularity objectives shatter large homogeneous populations at default `resolution=1.0` (`rare_extreme_50k` `K = 11` total clusters, giant split into 5 major pieces $\ge 1\%$, ARI `0.006`).
3. **Seed & row-order dependence:** Randomized node-visit orders produce varying partitions across shuffles and runs.
4. **No online transfer:** Clustering new cells requires re-running global graph clustering from scratch, shifting existing cluster assignments.

FISSURE addresses all four using **zero user-facing clustering knobs**:
- **Deterministic canonical ordering & shift invariance:** Centers inputs in `float64` (exact invariance to constant shifts up to $\ge 10^5$), canonically orders rows by exact full-data principal coordinates (`1.000000` determinism across repeated runs and random row permutations at a fixed hardware/thread configuration), and forms a deterministic, spatially independent SplitMix32 50/50 split $S_1 \sqcup S_2$.
- **Exact mutual-best-neighbor flow hierarchy (strictly on $S_1$):** Builds a scale-free inner-half median local-shell affinity graph ($k_{\text{graph}} = \max(6, \lceil 2\ln N \rceil)$) and contracts strictly reciprocal best neighbors under symmetric normalized conductance $W(A, B)/\sqrt{\operatorname{vol}(A)\operatorname{vol}(B)}$ all the way to a complete binary tree (`N1 - 1` merges), linking disconnected components by nearest Euclidean centroid.
- **One unified exact held-out valley certification (strictly on $S_2$):** For every candidate merge with both sides spanning at least half a neighborhood ball ($\max(4, \lfloor k_{\text{graph}}/2 \rfloor)$), fits the closed-form Schäfer–Strimmer (2005) Fisher discriminant $w^*$ and fallback-free symmetric quartile central-tube Fiedler polyline arc-length coordinate strictly on $S_1$, selects the optimal Laplace-buffered 3-interval valley $(a, b, c, d)$ on $S_1$, and certifies separation on held-out $S_2$ using the exact finite-sample distribution-free binomial unimodality p-value $\max(p_{\text{lin}}, p_{\text{arc}}) \le \alpha$ (disconnected pairs with zero cross-edges certify directly along $w^*$).
- **Full hierarchy, online `predict()`, and megascale scaling:** Emits a strictly monotone SciPy-compatible `linkage_` matrix (so `cut(k)` returns exactly `k` clusters matching `predict(X_new, n_clusters=k)` IDs), assigns unseen cells at `431k–534k cells/s` without mutating reference labels while scoring OOD novelty, and uses a documented memory/VRAM Voronoi coarsening path above `150,000` rows to scale cleanly to `10M` cells in `52.1 s` (`4.32 GB VRAM`).

---

## Constant & Implementation Audit

FISSURE exposes zero dataset-specific clustering tuning knobs. Every fixed numerical constant and computational guardrail in `src/fissure/` is documented transparently below:

| Quantity | Formula / Value | Role & Justification |
|---|---|---|
| Neighborhood degree $k_{\text{graph}}$ | $\max(6, \min(N-1, \lceil 2\ln N \rceil))$ | Connectivity scaling for $k$-NN graphs (floored at 6 for small $N$) |
| Local shell scale $\tau_i^2$ | Median of $d^2_{i,(r)} - \rho_i^2$ over inner half $r \in [2, \max(3, \lfloor k/2 \rfloor)]$ | Dimensionless local scale; relative floor `1e-6`; exponent clipped at `50.0` |
| Canonical row ordering | Top $\min(3, D)$ full-data PCs (`eigh` $D \le 128$, `12` power steps $D > 128$) + $\|x_i\|_2^2$ tie-breaker | Exact permutation-invariant canonical sorting (`_graph.py`) |
| 50/50 cross-fitting split | SplitMix32 bit-mix (`0x45D9F3B`) over canonical ranks | Deterministic, row-order-invariant, spatially independent split $S_1 \sqcup S_2$ |
| Minimum certified cluster size | $\max(4, \lfloor k_{\text{graph}}/2 \rfloor)$ per fold (~12 points/side in $S_1$ for connected pairs under the 0.25 tube + 3 flank minimum) | A cluster must span at least half a neighborhood ball (and populate both tube flanks when connected) |
| Family-wise level $\alpha$ | $(1 / (\ln N)^2) / M_{\text{cand}}$ | Decaying Bonferroni budget across all $M_{\text{cand}}$ candidate merges above `min_sz` |
| $S_1$ valley search grid | 11 side quantiles (`0.001..0.999`) per side + 19 linear midpoint ticks, `+1` Laplace buffer, $\ge 3$ flank counts | Scale-invariant candidate boundary search strictly on $S_1$; exact `binom.cdf` on $S_2$ |
| Fisher covariance shrinkage $\lambda^*$ | Exact closed-form Schäfer–Strimmer (2005) on $\le 1024$-stride subsample (`1e-6` relative variance floor; exact Woodbury dual when $n < D$) | Zero-constant covariance shrinkage (`lam_eff = max(lam, 1e-9)` in $n < D$ Woodbury dual); avoids $O(D^3)$ blowup on wide $n \ll D$ inputs |
| Central-tube Fiedler arc-length | Dense `eigh` ($n \le 140$) / deflated Lanczos `eigsh` (`k=1, LA, tol=1e-6, maxiter=2000`); $K \in [3, 21]$ polyline knots (`min_seg = 1e-3*L/K`); symmetric quartile tube $r_{\text{thr}} = \max(q_{0.25}(r_A), q_{0.25}(r_B))$ | Runs identically on all connected pairs of any size with zero fallback branch; eliminates conformal stretching, endpoint clamping, and 2D sheet dumbbell artifacts |
| Boundary polish & linkage | `3` soft Markov diffusion steps (`Pf @ Y`; dense $K \le 512$, sparse CSR $K > 512$); `1e-6` monotonicity step | Smooths hold-out boundaries and guarantees distinct heights for `cut(k)` |
| Runtime/VRAM scaling switches | Exact CPU $k$-NN (`cKDTree` $D \le 8$; Numba exact $D > 8, N \le 75\text{k}$), CPU Voronoi-IVF (`n_probe=28`, $N > 75\text{k}$ and $> 2\text{k}$ queries), GPU exact ($N \le 100\text{k}$), GPU IVF (`n_probe=16`, $100\text{k} < N \le 150\text{k}$), megascale Voronoi coarsening (`65,536` `float64`-accumulated centroids, `3` GPU / `2` CPU Lloyd passes, $N > 150\text{k}$) | Explicit runtime/VRAM scaling paths (not statistical tuning switches); `float64` reduction ensures empirical CUDA determinism |

---

## Installation

```bash
pip install fissure-cluster            # CPU (NumPy + SciPy + Numba)
pip install "fissure-cluster[gpu]"     # + PyTorch CUDA acceleration
pip install "fissure-cluster[anndata]" # + Scanpy / AnnData drop-in wrapper
```

## Quick Start

### NumPy / scikit-learn API
```python
from fissure import Fissure

# 1. Zero-tuning clustering (auto-detects CUDA GPU if available)
model = Fissure().fit(X)              # X: (N, D) float32/float64 array
labels = model.labels_                # Certified leaf clusters (0 .. K-1)
coarse = model.cut(n_clusters=5)      # Exact 5-cluster cut of linkage_

# 2. Online transfer to unseen points (reference labels unchanged)
probs, novelty = model.predict_proba(X_new)
pred_labels = model.predict(X_new)
pred_coarse = model.predict(X_new, n_clusters=5)
```

### Drop-in Scanpy / AnnData Replacement for `sc.tl.leiden`
```python
import fissure

fissure.tl.fissure(adata)                      # Uses adata.obsm["X_pca"] automatically
adata.write_h5ad("clustered.h5ad")             # Strictly HDF5-serializable metadata
fissure.tl.predict(adata_query, adata)         # Works before or after write_h5ad / read_h5ad
```

---

## Benchmarks (Zero Resolution Tuning, Warmed H100 GPU & CPU)

All benchmark numbers below are read verbatim from [`benchmarks/final_scorecard.json`](benchmarks/final_scorecard.json) and [`benchmarks/baselines_dev.json`](benchmarks/baselines_dev.json) using uniform half-up rounding (`ROUND_HALF_UP`). All timings are warmed wall-clock measurements (metric columns show GPU metrics, which match CPU with `1.0000` ARI parity on all 18 datasets, paired with `(GPU time / CPU time)`). [`benchmarks/run_benchmarks.py`](benchmarks/run_benchmarks.py) provides a standalone companion script covering the 6 synthetic null distributions, a synthetic rare-population stress test, and a 35k-point synthetic multiscale hierarchy test.

![Null calibration and hierarchy/scaling benchmarks](figures/fig1_null_and_resolution_limit.png)

### 1. Null Calibration (Ground Truth $K = 1$)
| Dataset ($N, D$) | **FISSURE v0.4.1** (GPU / CPU) | Leiden (`1.0`) | Louvain | PhenoGraph | HDBSCAN |
|---|---:|---:|---:|---:|---:|
| Isotropic 50D Gaussian (`10k`) | **1 (0.71s / 1.55s)** | 36 | 33 | 16 | 0 (100% noise) |
| Anisotropic Power-Law 50D (`10k`) | **1 (0.60s / 1.28s)** | 10 | 8 | 9 | 0 (100% noise) |
| Heavy-Tailed Student-$t_4$ 50D (`10k`) | **1 (0.88s / 1.60s)** | 9 | 9 | 7 | 0 (100% noise) |
| 3D Swiss Roll (`15k`) | **1 (0.65s / 0.69s; 11/12 / 23/24 pub)** | 53 | 52 | 37 | 2 (8% noise) |
| Smooth 10-Harmonic Trajectory (`10k`) | **1 (0.66s / 1.35s; 12/12 / 24/24 pub)** | 10 | 10 | 10 | 3 (97% noise) |
| Curved 2D Uniform Sheet (`10k`) | **1 (0.56s / 1.26s; 8/12 / 12/24 pub)** | 12 | 10 | 12 | 4 (97% noise) |
| 1M-Cell 32D Gaussian (`1M`) | **1 (13.70s, 4.32 GB)** | — | — | — | — |

Multi-seed adversarial null and power sweeps (recorded in `final_scorecard.json`, curved nulls evaluated with the published `benchmarks/run_benchmarks.py` generator on seeds `100..111` and 24 fresh seeds `900..923`): 3D Swiss Roll `15k`: `11/12` (`23/24` fresh) `K=1`; Smooth Trajectory `10k`: `12/12` (`24/24` fresh) `K=1`; Curved Uniform Sheet `10k`: `8/12` (`12/24` fresh) `K=1`; 2D standard Gaussian `N=20k`: `7/8` `K=1`; 5D Cauchy `N=2k`: `20/20` `K=1`; 5D Cauchy `N=10k`: `10/10` `K=1`; 2D Banana `N=3k`: `20/20` `K=1`; 10D closed Ring `N=2k`: `0/5` `K=1` (see Limitation 2); 8 extended null families ($t_2, t_3$, Lognormal, Exponential, Gamma, Poisson, Laplace, Scale Mixture): `8/8` `K=1`; 2D $8\sigma$ bimodal `N=6k`: `10/10` `K=2`; 3D $8\sigma$ bimodal `N=12k`: `10/10` `K=2`; 10D $8\sigma$ bimodal `N=10k`: `10/10` `K=2`; 50D $5\sigma$ bimodal `N=10k`: `10/10` `K=2`.

### 2. Resolution Limit & 3-Level Multiscale Hierarchy
| Benchmark | Metric | **FISSURE v0.4.1** (GPU / CPU) | Leiden (`res=1.0`) | Leiden (`res=0.2`) | Louvain | HDBSCAN |
|---|---|---:|---:|---:|---:|---:|
| **`rare_extreme_50k`** (50k giant + five 0.05%–0.2% rare) | $K$ / ARI / Rare F1 / Giant Intact | K=1, ARI 0.000, rF1 0.002, **100%** (7.39s / 21.83s) | K=11, ARI 0.006, rF1 0.939, 24% | K=6, ARI 0.990, rF1 0.986, 100% | K=13, ARI 0.004 | K=2, ARI -0.001 (71% noise) |
| **`multiscale_imbalanced_40k`** (200× imbalance, 3 levels) | Leaf / Mid / Super ARI | **0.997 / 1.000 / 1.000** (K=23, 3.11s / 12.87s) | 1.000 (flat) | 1.000 (flat) | 1.000 (flat) | 1.000 (0% noise) |
| **`hierarchical_tree_30k`** (3 → 12 → 60 nested) | Leaf / Mid / Super ARI | **1.000 / 1.000 / 1.000** (K=60, 4.87s / 11.04s) | 1.000 (flat) | 1.000 (flat) | 1.000 (flat) | 1.000 (0% noise) |

*Note on hierarchy & rare benchmarks:* On `rare_extreme_50k`, FISSURE v0.4.0's single unified binomial valley test keeps 100% of the 50k homogeneous giant unsplit (`K = 1`), whereas default Leiden (`res=1.0`) reports `K = 11` total clusters and shatters the giant (`24%` largest piece, `ARI 0.006`); however, without v0.3.0's bespoke rare-cluster rescue path, v0.4.0 merges the five `< 0.2%` populations (`25–100` cells) into the giant (`ARI 0.000`), while oracle-tuned Leiden (`res=0.2`) achieves `K = 6, ARI 0.990`. Both synthetic hierarchy benchmarks have well-separated leaf blobs (`ARI 1.000` for baselines at the leaf level); mid and super ARI evaluate `model.cut(k)` at the known hierarchy level counts.

### 3. Real High-Dimensional & Single-Cell Atlas Benchmarks
*(Four single-cell sets—`pbmc3k`, `paul15`, `human_pancreas`, `human_lung`—were originally held out during v0.1.0 design and are retained here as fixed validation suites.)*

![Real and single-cell benchmarks and runtime scaling](figures/fig2_benchmarks_and_blind_eval.png)

| Dataset ($N$, True $K$) | **FISSURE v0.4.1** (GPU / CPU) | Leiden (`res=1.0`) | Leiden Sweep (`0.2–5.0`) ARI | Louvain | PhenoGraph | HDBSCAN |
|---|---:|---:|---:|---:|---:|---:|
| **MNIST** (70,000, 10) | K=11, ARI 0.798, NMI 0.858 (8.73s / 33.70s) | K=13, ARI 0.850, NMI 0.886 (10.97s) | 0.262–0.905 | ARI 0.785 | — | ARI 0.052 (83% noise) |
| **Fashion-MNIST** (70,000, 10) | K=11, ARI 0.419, NMI 0.596 (8.48s / 33.74s) | K=23, ARI 0.387, NMI 0.604 (10.31s) | 0.142–0.467 | ARI 0.412 | — | ARI 0.026 (35% noise) |
| **Human Immune** (33,506, 16) | K=23, ARI 0.340, NMI 0.615, rF1 0.402 (4.29s / 11.72s) | K=39, ARI 0.282, NMI 0.639 (5.01s) | 0.168–0.386 | ARI 0.298 | ARI 0.318 (18.5s) | ARI 0.269 (36% noise) |
| **Human Heart** (60,668, 66) | K=30, ARI 0.106, NMI 0.563, rF1 0.205 (10.45s / 30.40s) | K=43, ARI 0.081, NMI 0.563 (8.31s) | 0.039–0.252 | ARI 0.082 | — | ARI 0.577 (28% noise) |
| **Hydra Atlas** (22,707, 38) | K=13, ARI 0.354, NMI 0.680, rF1 0.239 (3.19s / 6.66s) | K=37, ARI 0.611, NMI 0.823 (3.01s) | 0.367–0.617 | ARI 0.621 | ARI 0.611 (13.7s) | ARI 0.134 (52% noise) |
| **Human Pancreas*** (16,382, 14) | K=22, ARI 0.392, NMI 0.645, rF1 0.044 (2.24s / 4.63s) | K=31, ARI 0.296, NMI 0.665 (3.17s) | 0.158–0.411 | ARI 0.316 | ARI 0.314 (9.4s) | ARI 0.111 (43% noise) |
| **Human Lung*** (32,472, 17) | K=26, ARI 0.419, NMI 0.711, rF1 0.026 (4.04s / 11.16s) | K=41, ARI 0.427, NMI 0.734 (4.48s) | 0.224–0.484 | ARI 0.416 | ARI 0.387 (18.1s) | ARI 0.214 (40% noise) |
| **PBMC 3k*** (2,638, 8) | K=2, ARI 0.355, NMI 0.516, rF1 0.043 (0.21s / 0.24s) | K=8, ARI 0.928, NMI 0.901, rF1 0.929 (0.36s) | 0.141–0.928 | ARI 0.914 | ARI 0.937 (3.3s) | ARI 0.000 (100% noise) |
| **Paul15 Myeloid*** (2,730, 19) | K=2, ARI 0.134, NMI 0.344, rF1 0.018 (0.19s / 0.22s) | K=10, ARI 0.365, NMI 0.577 (0.39s) | 0.169–0.365 | ARI 0.335 | ARI 0.340 (4.3s) | ARI 0.238 (24% noise) |

### 4. Megascale Scaling (H100 GPU) & Online `predict()`
- **`atlas_1M_20cls_rare`** (`1,000,000 × 32`, 20 classes incl. 0.05% rare, well-separated blobs): `K = 19`, ARI **`0.9994`**, 0.05% rare F1 `0.0114` across `8/8` seeds (`77–84`; `0.05%` class merged under unweighted 65k Voronoi coarsening, see Limitation 5) in **`10.05 s`** (`4.32 GB VRAM`, **3/3 consecutive runs bit-identical** and strictly row-permutation-invariant).
- **`atlas_10M_20cls_rare`** (`10,000,000 × 32`, 20 classes incl. 0.05% rare, well-separated blobs): `K = 19`, ARI **`0.9988`**, 0.05% rare F1 `0.0053` in **`52.14 s`** (`4.32 GB VRAM`; see Limitation 5 on 0.05% centroid dilution).
- **Online `predict()` on `mnist_70k`** (11,211 unseen queries, 2 held-out OOD digits): **`431,484` cells/s** (`0.026 s`), reference labels unchanged (`99.90%` self-prediction agreement), test ARI **`0.927`** (`NMI 0.928`), OOD novelty AUROC **`0.878`**, row-permutation ARI **`1.0000`**.
- **Online `predict()` on `hydra_22k`** (4,348 unseen queries, 2 held-out OOD types): **`534,285` cells/s** (`0.008 s`), reference labels unchanged (`99.99%` self-prediction agreement), test ARI **`0.390`** (`NMI 0.717`), OOD novelty AUROC **`0.902`**, row-permutation ARI **`1.0000`**.

---

## Honest Limitations & Tradeoffs

1. **Small-$n$ & extreme-minority conservatism (no bespoke rare rescue path):** FISSURE v0.4.0 uses a single distribution-free 3-interval binomial valley law with Bonferroni control across all candidate merges. When a population is both very small and heavily outnumbered (`rare_extreme_50k` 25–100 cells vs 50,000; `pbmc3k` 15 Megakaryocytes), the binomial minimum sample-size floor prevents rejection at $\alpha \sim 10^{-6}$, conservatively preserving the parent cluster intact rather than introducing an uncalibrated heuristic override.
2. **Continuous differentiation trajectories, saddle sheets & closed loops (`paul15`, `Sheet`, `Ring S^1`):** Because FISSURE requires an explicit held-out 1D density valley, smooth differentiation continua (`paul15`, `K = 2`, ARI `0.134`) are intentionally under-partitioned compared to modularity binning (`Leiden 1.0`, ARI `0.365`). On the published 50D high-curvature saddle-wave uniform sheet (`benchmarks/run_benchmarks.py`), multi-seed null pass rate is `8/12` (`12/24` fresh). On closed 1D loops (`Ring S^1`, `0/5` `K = 1`), the 2-to-1 Fiedler projection collapses the two semicircles across the empty center of the ring, so the central quartile tube passes through the ring's interior and splits the loop.
3. **Unintegrated multi-donor batches & oracle-tuned Leiden sweeps:** On unintegrated multi-donor scRNA-seq (`human_pancreas`, `human_lung`, `immune_33k`), genuine donor-to-donor batch gaps are certified as separate clusters unless batches are integrated first. An oracle-tuned Leiden resolution sweep (`0.2–5.0`) beats zero-tuning FISSURE on all 9 real datasets when ground-truth resolution is known in advance; default Leiden `res=1.0` leads FISSURE on `mnist_70k`, `hydra_22k`, `human_lung`, `pbmc3k`, and `paul15`, while FISSURE leads default Leiden on `fmnist_70k`, `immune_33k`, `heart_60k`, and `human_pancreas` without tuning and with calibrated unimodal, Swiss-roll (`23/24`), and trajectory (`24/24`) null behavior (saddle sheet `12/24`).
4. **Duplicate rows & CPU thread-count determinism:** Exact multi-fold duplicate rows (e.g., $\ge 4\times$ copies) or low-dimensional discrete integer data with heavy ties can appear in both folds of the split; deduplicate inputs before fitting if exact duplicates are expected. Repeated runs and random row permutations are bit-identical at all scales (including `N > 150k`) at a fixed device and thread count, while floating-point reduction order in multithreaded CPU BLAS/Numba can cause minor boundary shifts across different thread counts. Resampling stability (`10×` random 99% subsamples on GPU): `pbmc3k` median ARI `0.580` (`0.355–0.582`), `human_pancreas` `0.415` (`0.378–0.427`), `hydra_22k` `0.383` (`0.361–0.453`), `heart_60k` `0.095` (`0.087–0.139`), `mnist_70k` `0.810` (`0.715–0.842`) — zero catastrophic collapses.
5. **CPU/GPU parity & megascale Voronoi scaling:** Up to `N = 75,000`, FISSURE uses exact $k$-NN on both CPU and GPU, giving **`1.0000–1.0000`** CPU/GPU ARI parity across all 18 benchmarks (`1.0000` on all 18) with **`2.9×–4.0×`** GPU speedups on 50k–70k datasets (`1.1×–4.1×` across all 18). Above `N = 150,000`, FISSURE switches to a documented memory/runtime Voronoi micro-quantization (`65,536` unweighted centroids with `float64` accumulation) that scales to 10M cells in ~52 s and 4.3 GB VRAM, which dilutes extreme-minority populations near `0.05%` (`K = 19`, ARI `0.9994` across `8/8` seeds at 1M and `K = 19`, ARI `0.9988` at 10M). Megascale accuracy above 150k is validated on separated blobs and permutation-invariance upsamples (250k Hydra: `inter-order ARI = 1.000000`).

---

## License & Citation

Released under the [MIT License](LICENSE). See [`CITATION.cff`](CITATION.cff) for citation metadata.
