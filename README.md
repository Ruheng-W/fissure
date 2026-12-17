# FISSURE (v0.6.0)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF%20(v0.1.0%20preprint)-b31b1b.svg)](paper/FISSURE.pdf)

**Zero-Tuning Multiscale Statistical-Flow Hierarchical Clustering for Single-Cell and High-Dimensional Data**

https://github.com/user-attachments/assets/eb591444-1c54-4f03-8ede-07876bb745b8

*FISSURE v0.1.0 — Twenty-five in a crowd (4:49 explainer; [full 1080p60 master MP4](https://github.com/openevidence/fissure/releases/download/v0.4.1/FISSURE_explainer_1080p60.mp4)).*


FISSURE is a zero-tuning-knob replacement for Leiden and Louvain clustering. Instead of optimizing a flat modularity objective with an arbitrary, hand-tuned `resolution` scalar, FISSURE constructs a complete deterministic bottom-up binary hierarchy via the reducible Paris modularity-resolution criterion $\gamma^*(A, B) = V \cdot W(A, B) / (\operatorname{vol}(A)\operatorname{vol}(B))$ on a canonical local-shell affinity graph, and certifies every candidate cluster merge on a held-out sample split using one unified exact finite-sample 3-interval binomial unimodality test.

### What's New in v0.6.0 (Paris Hierarchy, Fermat Principal Curves & Phantom-Edge Removal)
- **Phantom-edge removal (`src/fissure/_graph.py`, `_core.py`):** Drops directed $k$-NN edges with exponent $e_{ij} > 50.0$ instead of clamping them to $e^{-50} \approx 1.93 \times 10^{-22} > 0$. Previously, any small cluster with $|B_1| \le k_{\text{graph}} = \lceil 2\ln N_1 \rceil$ was forced by the pigeonhole principle to emit positive-weight phantom edges into its nearest neighbor even at $1{,}000\sigma$ separation, tripping the connected-pair curve branch and collapsing tiny clusters. Removing the phantom floor yields monotonic $K = 2$ recovery across all tested $1{,}000\sigma$ pairs above `min_sz` (`5,000 vs 20..50` and `20,000 vs 24..50`), resolves `atlas_1M_20cls_rare` and `atlas_10M_20cls_rare` to exact `K = 20, ARI = 1.000, rare F1 = 1.000` (was `K = 19`, rare F1 `0.0114` / `0.0053`), and adds an absorbing self-loop for isolated vertices (`deg <= 1e-15`) in the 3-step harmonic boundary polish so they keep their assigned label.
- **Fermat-geodesic-initialized Hastie–Stuetzle principal curve (`src/fissure/_stats.py`):** Replaces the spectral Fiedler vector (`eigsh`) and equal-count polyline binning with a deterministic centroid-nearest-point (sample medoid) bidirectional-Dijkstra Fermat geodesic (edge cost $d_{uv}^2$, $\alpha = 2$) on the induced subgraph $W_1[A_1 \cup B_1]$ (using a preallocated timestamped workspace with zero CSR slicing), denoised by local $W_1$-weighted subgraph averaging and 4 passes of endpoint-pinned Laplacian smoothing, resampled to $K \le 21$ knots at **equal Euclidean arc length** with pinned endpoints, and refined with 2 iterations of Hastie–Stuetzle (1989) median-tube (`0.50`) principal-curve averaging (keeping the two end knots confined to their own side's bin mean when `>= 3` points). This eliminates `eigsh` and `ArpackNoConvergence`, fixes 2-to-1 spectral folding on closed loops (`Ring S^1` `0/5 -> 20/20` in 10D and `20/20` in 2D), eliminates equal-count knot erasure on imbalanced pairs, and uses a strictly scale-invariant valley tolerance (`1e-12 * span`).
- **Strictly reducible Paris hierarchy & Nearest-Neighbor Chain (`src/fissure/_graph.py`, `_core.py`):** Replaces the non-reducible $W(A, B) / \sqrt{v_A v_B}$ Borůvka contraction (which inflated neighbor affinities by up to $\sqrt{2}\times$ on merges, producing single-pair hub rounds and non-monotone inversions) with the exact reducible Paris modularity-resolution score $\gamma^*(A, B) = V \cdot W(A, B) / (v_A v_B)$ computed via a Numba sparse Nearest-Neighbor Chain (matching brute-force global-max Paris to $\sim 5 \times 10^{-16}$) and unified into `_build_certified_linkage` (height $\ln(1 + 1/\gamma^*)$). Multi-seed 2D/3D Gaussian null pass rates improve to **`39/40`** (2D) and **`40/40`** (3D) at $N = 20\text{k}$.
- **Corrected Riemannian area-uniform saddle-sheet benchmark (`benchmarks/run_benchmarks.py`):** Uniform parameter-space sampling of $X(u, v) = (3u, 3v, 1.2\sin(\pi u)\cos(\tfrac{\pi}{2}v))$ induces a genuine `1.61×` surface-density valley at $u = 0$ between symmetric Jacobian modes at $u = \pm 0.5$ because $f \propto 1/\sqrt{\det g}$. `benchmarks/run_benchmarks.py` now uses exact $\sqrt{\det g(u, v)}$ rejection sampling for `null_uniform_sheet_10k` (**`20/20`** over 20 seeds, **`38/40`** over 40 seeds), while `final_scorecard.json` also records the legacy parameter-uniform generator (`9/12` / `17/24`, up from `8/12` / `12/24`).
- **Real-world gains, speedups & honest tradeoffs:** On the exact same H100 GPU, `mnist_70k` rises from ARI `0.798` (`NMI 0.858`) to **`0.913`** (`NMI 0.910`, `K = 11`, beating default Leiden `0.850` and the `0.2–5.0` Leiden sweep max `0.905`), `hydra_22k` rises `0.354 -> 0.377`, `immune_33k` `0.340 -> 0.346`, `human_pancreas` `0.392 -> 0.407`, and online `mnist_70k` transfer rises `0.927 -> 0.936`. Warmed H100 GPU runtimes across all nine `22k–70k` datasets drop **`1.22×–2.74×`** vs the v0.4.1 scorecard (`rare_extreme_50k` `7.39s -> 2.70s`, `mnist_70k` `8.73s -> 5.17s`, `heart_60k` `10.45s -> 6.09s`, `hydra_22k` `3.19s -> 1.81s`, `multiscale_imbalanced_40k` `3.11s -> 2.55s`) and **`1.30×–4.68×`** vs the same-host H100 v0.4.1 rerun (`12.63s -> 2.70s`, `9.28s -> 5.17s`, `11.34s -> 6.09s`, `3.49s -> 1.81s`, `3.31s -> 2.55s`), and `null_1M_32d` drops `13.70s -> 9.43s`. Tradeoffs: `fmnist_70k` ARI shifts `0.419 -> 0.381` (`NMI 0.596 -> 0.609`, `K = 11 -> 10`), `immune_33k` rare F1 drops `0.402 -> 0.203`, `hydra_22k` rare F1 drops `0.239 -> 0.199`, `human_lung` ARI shifts `0.419 -> 0.411`, `swiss_roll_15k` fresh 24-seed pass shifts `23/24 -> 21/24` (`11/12` on published seeds), `atlas_10M_20cls_rare` is `63.75s` (vs `52.14s`), online `hydra_22k` test ARI shifts `0.390 -> 0.353` (`NMI 0.717 -> 0.650`, OOD AUROC `0.902 -> 0.894`), `mnist_70k` predict throughput shifts `431k -> 403k` cells/s, `heart_60k` shows `0.8937` GPU/CPU ARI parity (CPU ARI `0.087` vs GPU `0.106`, v0.4.1 `0.106`; `K = 30` on both; the other `17/18` datasets are `1.0000`), and CPU wall-clock times in `final_scorecard.json` are `0.93×` on `null_swiss_roll_3d_15k` and `1.04×–2.93×` higher on the other 17 datasets than the v0.4.1 scorecard (measured on a different CPU host; no same-host CPU v0.4.1 baseline was recorded). Keeping `q_tube = 0.25` preserves curved-sheet calibration, so connected `< 0.2%` extreme-minority pairs (`rare_extreme_50k`, `5,000 vs 50` at `5–8σ`) remain conservatively merged into the giant (`K = 1`).
- **Candidate ideas evaluated and intentionally dropped:** Full-$S_2$ Euclidean convex-cylinder projection (`p_lin` over all $S_2$) raised 2D Gaussian `39/40 -> 40/40` but collapsed `mnist_70k` `0.877 -> 0.501` due to third-cluster shadowing in 50D; isotropic Weyl-reach tube capping (`||y|| <= 0.5 * R_reach`) and `q_tube > 0.25` failed on high-D noise norms and finite-width 2D curved sheets (`swiss_roll` dropped `11/12 -> 3/12` at `0.35`); and $S_1$-screened Bonferroni multiplicity barely shrank `M_cand` (`1,625 -> 1,140`) while lowering `mnist_70k` and 2D Gaussian calibration. All three were cleanly dropped rather than patched with rescue branches.

### Previous Releases (v0.4.0–v0.4.1)
- **v0.4.1:** Added `canonical_row_order(Xc)` before Voronoi micro-quantization seeding for exact row-permutation invariance above `N = 150,000`, and floored Woodbury dual and dense Fisher shrinkage at `lam_eff = max(lam, 1e-9)`.
- **v0.4.0:** Removed the v0.1–v0.3 multi-tier decision wrapper and bespoke rare-cluster rescue paths in favor of one unified exact finite-sample $S_1$-frozen 3-interval binomial valley law, closed-form Schäfer–Strimmer Fisher discriminant (with Woodbury $O(n^2 D + n^3)$ dual when $n < D$), and a spatially independent SplitMix32 50/50 split.

---

## Why FISSURE?

Standard graph clustering methods suffer from four structural pathologies:
1. **Unimodal hallucination:** Leiden, Louvain, and PhenoGraph all hallucinate `7–53` spurious clusters on unimodal Gaussian, Student-$t$, and smooth curved manifold nulls (and HDBSCAN drops up to `100%` of points as noise).
2. **Resolution limit:** Flat modularity objectives shatter large homogeneous populations at default `resolution=1.0` (`rare_extreme_50k` `K = 11` total clusters, giant split into 5 major pieces $\ge 1\%$, ARI `0.006`).
3. **Seed & row-order dependence:** Randomized node-visit orders produce varying partitions across shuffles and runs.
4. **No online transfer:** Clustering new cells requires re-running global graph clustering from scratch, shifting existing cluster assignments.

FISSURE addresses all four using **zero user-facing clustering knobs**:
- **Deterministic canonical ordering & shift invariance:** Centers inputs in `float64` (exact invariance to constant shifts up to $\ge 10^5$), canonically orders rows by exact full-data principal coordinates (`1.000000` determinism across repeated runs and random row permutations at a fixed hardware/thread configuration, including `N > 150k`), and forms a deterministic, spatially independent SplitMix32 50/50 split $S_1 \sqcup S_2$.
- **Exact Paris modularity-resolution hierarchy (strictly on $S_1$):** Builds a scale-free inner-half median local-shell affinity graph ($k_{\text{graph}} = \max(6, \lceil 2\ln N \rceil)$, dropping phantom edges with $e_{ij} > 50$) and contracts the exact reducible Paris hierarchy $\gamma^*(A, B) = V \cdot W(A, B) / (v_A v_B)$ via a Numba Nearest-Neighbor Chain to a complete binary tree (`N1 - 1` merges), linking disconnected components by nearest Euclidean centroid.
- **One unified exact held-out valley certification (strictly on $S_2$):** For every candidate merge with both sides spanning at least half a neighborhood ball ($\max(4, \lfloor k_{\text{graph}}/2 \rfloor)$), fits the closed-form Schäfer–Strimmer (2005) Fisher discriminant $w^*$ and (for connected pairs) the Fermat-geodesic-initialized Hastie–Stuetzle principal-curve arc-length coordinate strictly on $S_1$, selects the optimal Laplace-buffered 3-interval valley $(a, b, c, d)$ on $S_1$, and certifies separation on held-out $S_2$ using the exact finite-sample distribution-free binomial unimodality p-value $\max(p_{\text{lin}}, p_{\text{arc}}) \le \alpha$.
- **Full hierarchy, online `predict()`, and megascale scaling:** Emits a strictly monotone SciPy-compatible `linkage_` matrix (so `cut(k)` returns exactly `k` clusters matching `predict(X_new, n_clusters=k)` IDs), assigns unseen cells at `403k–543k cells/s` without mutating reference labels while scoring OOD novelty, and uses a documented memory/VRAM Voronoi coarsening path above `150,000` rows to scale cleanly to `10M` cells in `63.75 s` (`4.36 GB VRAM`).

---

## Constant & Implementation Audit

FISSURE exposes zero dataset-specific clustering tuning knobs. Every fixed numerical constant and computational guardrail in `src/fissure/` is documented transparently below:

| Quantity | Formula / Value | Role & Justification |
|---|---|---|
| Neighborhood degree $k_{\text{graph}}$ | $\max(6, \min(N-1, \lceil 2\ln N \rceil))$ | Connectivity scaling for $k$-NN graphs (floored at 6 for small $N$) |
| Local shell scale $\tau_i^2$ | Median of $d^2_{i,(r)} - \rho_i^2$ over inner half $r \in [2, \max(3, \lfloor k/2 \rfloor)]$ | Dimensionless local scale; relative floor `1e-6`; edges with $e_{ij} > 50.0$ are dropped (no phantom floor) |
| Canonical row ordering | Top $\min(3, D)$ full-data PCs (`eigh` $D \le 128$, `12` power steps $D > 128$) + $\|x_i\|_2^2$ tie-breaker | Exact permutation-invariant canonical sorting (`_graph.py`) |
| 50/50 cross-fitting split | SplitMix32 bit-mix (`0x45D9F3B`) over canonical ranks | Deterministic, row-order-invariant, spatially independent split $S_1 \sqcup S_2$ |
| Proposal hierarchy | Paris modularity-resolution $\gamma^*(A, B) = V \cdot W(A, B) / (v_A v_B)$ via Nearest-Neighbor Chain | Strictly reducible, zero contraction thresholds, canonical $(-\gamma^*, \text{depth}, \min\text{leaf})$ ordering |
| Minimum certified cluster size | $\max(4, \lfloor k_{\text{graph}}/2 \rfloor)$ per fold | A cluster must span at least half a neighborhood ball |
| Family-wise level $\alpha$ | $(1 / (\ln N)^2) / M_{\text{cand}}$ | Decaying Bonferroni budget across all $M_{\text{cand}}$ candidate merges above `min_sz` |
| $S_1$ valley search grid | 11 side quantiles (`0.001..0.999`) per side + 19 linear midpoint ticks, `+1` Laplace buffer, $\ge 3$ flank counts, `tol = 1e-12 * span` | Scale-invariant candidate boundary search strictly on $S_1$; exact `binom.cdf` on $S_2$ |
| Fisher covariance shrinkage $\lambda^*$ | Exact closed-form Schäfer–Strimmer (2005) on $\le 1024$-stride subsample (`1e-6` relative variance floor; exact Woodbury dual when $n < D$; `lam_eff = max(lam, 1e-9)`) | Zero-constant covariance shrinkage; avoids singular solves and $O(D^3)$ blowup on wide $n \ll D$ inputs |
| Fermat principal curve arc-length | Fermat edge cost $\max(d_{uv}^2, 10^{-12} \cdot \text{med}(\tau^2))$ (computed on post-floor $\tau^2 \ge 10^{-6} \cdot \text{med}(\tau^2_+) $), bidirectional Dijkstra on $W_1[A_1 \cup B_1]$ with `du < nd` tie guard, `4` pinned Laplacian passes, $K \le 21$ equal-arc-length knots (`min_seg = 1e-3 * L / K`), `2` Hastie–Stuetzle iterations over median tube (`0.50`, $\ge 3$ pts/bin, end knots refined within own side), central quartile tube `q_tube = 0.25` | Single-arc pinned principal curve; eliminates `eigsh`, closed-loop folding, and equal-count knot erasure; retains quartile tube for finite-width 2D curved sheets |
| Boundary polish & linkage | `3` soft Markov diffusion steps (`Pf @ Y` with absorbing self-loop for isolated `deg <= 1e-15` nodes; dense $K \le 512$, sparse CSR $K > 512$); Paris linkage height $\ln(1 + 1/\gamma^*)$ with `1e-300` denominator/score guard floors, `math.log1p(1e12)` + Ward-weighted centroid fallback for disconnected clusters, and `1e-6` monotonicity step | Smooths hold-out boundaries, preserves isolated-node labels, and guarantees distinct heights for `cut(k)` |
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

All FISSURE v0.6.0 numbers below are read verbatim from [`benchmarks/final_scorecard.json`](benchmarks/final_scorecard.json) (and baseline columns from `final_scorecard.json` / [`benchmarks/baselines_dev.json`](benchmarks/baselines_dev.json)) using uniform half-up rounding (`ROUND_HALF_UP`). All timings are warmed wall-clock measurements (metric columns show GPU metrics, paired with `(GPU time / CPU time)`; CPU parity is `1.0000` on `17/18` datasets and `0.8937` on `heart_60k`). [`benchmarks/run_benchmarks.py`](benchmarks/run_benchmarks.py) provides a standalone companion script covering the 6 synthetic null distributions (including the corrected $\sqrt{\det g}$ area-uniform saddle sheet), a synthetic rare-population stress test, and a synthetic multiscale hierarchy test. *(Note: the embedded preview figures below remain from v0.4.0/v0.4.1; the tables and JSON reflect v0.6.0.)*

![Null calibration and hierarchy/scaling benchmarks](figures/fig1_null_and_resolution_limit.png)

### 1. Null Calibration (Ground Truth $K = 1$)
| Dataset ($N, D$) | **FISSURE v0.6.0** (GPU / CPU) | Leiden (`1.0`) | Louvain | PhenoGraph | HDBSCAN |
|---|---:|---:|---:|---:|---:|
| Isotropic 50D Gaussian (`10k`) | **1 (0.58s / 2.65s)** | 36 | 33 | 16 | 0 (100% noise) |
| Anisotropic Power-Law 50D (`10k`) | **1 (0.50s / 2.20s)** | 10 | 8 | 9 | 0 (100% noise) |
| Heavy-Tailed Student-$t_4$ 50D (`10k`) | **1 (0.48s / 2.27s)** | 9 | 9 | 7 | 0 (100% noise) |
| 3D Swiss Roll (`15k`) | **1 (0.64s / 0.64s; 11/12 / 21/24)** | 53 | 52 | 37 | 2 (8% noise) |
| Smooth 10-Harmonic Trajectory (`10k`) | **1 (0.68s / 2.40s; 12/12 / 24/24)** | 10 | 10 | 10 | 3 (97% noise) |
| Curved 2D Uniform Sheet (`10k`) | **1 (0.55s / 3.67s; 20/20 / 38/40 area)** | 12 | 10 | 12 | 4 (97% noise) |
| 1M-Cell 32D Gaussian (`1M`) | **1 (9.43s, 4.36 GB)** | — | — | — | — |

Multi-seed adversarial null and power sweeps (recorded in `final_scorecard.json`): 3D Swiss Roll `15k`: `11/12` (`21/24` fresh) `K=1`; Smooth Trajectory `10k`: `12/12` (`24/24` fresh) `K=1`; Area-Uniform Saddle Sheet `10k` ($\sqrt{\det g}$ rejection): `20/20` (`38/40` over 40 seeds) `K=1` (legacy parameter-uniform generator, which has a `1.61×` Jacobian valley: `9/12` / `17/24` fresh); 2D standard Gaussian `N=20k`: `39/40` `K=1`; 3D standard Gaussian `N=20k`: `40/40` `K=1`; 5D Cauchy `N=2k`: `20/20` `K=1`; 5D Cauchy `N=10k`: `10/10` `K=1`; anisotropic 50D Student-$t_2$ `N=10k`: `10/10` `K=1`; 2D Banana `N=3k`: `20/20` `K=1`; 10D closed Ring `N=2k`: `20/20` `K=1`; 2D closed Ring `N=2k`: `20/20` `K=1`; 8 extended null families ($t_2, t_3$, Lognormal, Exponential, Gamma, Poisson, Laplace, Scale Mixture): `8/8` `K=1`; 2D $8\sigma$ bimodal `N=6k`: `10/10` `K=2`; 3D $8\sigma$ bimodal `N=12k`: `10/10` `K=2`; 10D $8\sigma$ bimodal `N=10k`: `10/10` `K=2`; 50D $5\sigma$ bimodal `N=10k`: `10/10` `K=2`; $1{,}000\sigma$ pigeonhole sweep: `K=2` monotonically for `5,000 vs 20..50` and `20,000 vs 24..50` (`5,000 vs 16` gives `K=1` at the `min_sz = 8` per-fold floor).

### 2. Resolution Limit & 3-Level Multiscale Hierarchy
| Benchmark | Metric | **FISSURE v0.6.0** (GPU / CPU) | Leiden (`res=1.0`) | Leiden (`res=0.2`) | Louvain | HDBSCAN |
|---|---|---:|---:|---:|---:|---:|
| **`rare_extreme_50k`** (50k giant + five 0.05%–0.2% rare) | $K$ / ARI / Rare F1 / Giant Intact | K=1, ARI 0.000, rF1 0.002, **100%** (2.70s / 45.32s) | K=11, ARI 0.006, rF1 0.939, 24% | K=6, ARI 0.990, rF1 0.986, 100% | K=13, ARI 0.004 | K=2, ARI -0.001 (71% noise) |
| **`multiscale_imbalanced_40k`** (200× imbalance, 3 levels) | Leaf / Mid / Super ARI | **0.997 / 1.000 / 1.000** (K=23, 2.55s / 33.18s) | 1.000 (flat) | 1.000 (flat) | 1.000 (flat) | 1.000 (0% noise) |
| **`hierarchical_tree_30k`** (3 → 12 → 60 nested) | Leaf / Mid / Super ARI | **1.000 / 1.000 / 1.000** (K=60, 3.88s / 19.10s) | 1.000 (flat) | 1.000 (flat) | 1.000 (flat) | 1.000 (0% noise) |

*Note on hierarchy & rare benchmarks:* On `rare_extreme_50k`, FISSURE keeps 100% of the 50k homogeneous giant unsplit (`K = 1`) in `2.70s` on GPU (down from `7.39s` in v0.4.1), whereas default Leiden (`res=1.0`) reports `K = 11` total clusters and shatters the giant (`24%` largest piece, `ARI 0.006`); however, because the five `< 0.2%` populations (`25–100` cells) remain connected to the giant at `~6.8σ` and the quartile tube (`q_tube = 0.25`) retains 25% of points per fold, FISSURE merges them into the giant (`ARI 0.000`), while oracle-tuned Leiden (`res=0.2`) achieves `K = 6, ARI 0.990`. Both synthetic hierarchy benchmarks have well-separated leaf blobs (`ARI 1.000` for baselines at the leaf level); mid and super ARI evaluate `model.cut(k)` at the known hierarchy level counts.

### 3. Real High-Dimensional & Single-Cell Atlas Benchmarks
*(Four single-cell sets—`pbmc3k`, `paul15`, `human_pancreas`, `human_lung`—were originally held out during v0.1.0 design and are retained here as fixed validation suites.)*

![Real and single-cell benchmarks and runtime scaling](figures/fig2_benchmarks_and_blind_eval.png)

| Dataset ($N$, True $K$) | **FISSURE v0.6.0** (GPU / CPU) | Leiden (`res=1.0`) | Leiden Sweep (`0.2–5.0`) ARI | Louvain | PhenoGraph | HDBSCAN |
|---|---:|---:|---:|---:|---:|---:|
| **MNIST** (70,000, 10) | **K=11, ARI 0.913, NMI 0.910** (5.17s / 41.86s) | K=13, ARI 0.850, NMI 0.886 (10.97s) | 0.262–0.905 | ARI 0.785 | — | ARI 0.052 (83% noise) |
| **Fashion-MNIST** (70,000, 10) | K=10, ARI 0.381, NMI 0.609 (5.04s / 41.70s) | K=23, ARI 0.387, NMI 0.604 (10.31s) | 0.142–0.467 | ARI 0.412 | — | ARI 0.026 (35% noise) |
| **Human Immune** (33,506, 16) | K=23, ARI 0.346, NMI 0.620, rF1 0.203 (2.74s / 14.88s) | K=39, ARI 0.282, NMI 0.639 (5.01s) | 0.168–0.386 | ARI 0.298 | ARI 0.318 (18.5s) | ARI 0.269 (36% noise) |
| **Human Heart** (60,668, 66) | K=30, ARI 0.106, NMI 0.558, rF1 0.212 (6.09s / 36.81s) | K=43, ARI 0.081, NMI 0.563 (8.31s) | 0.039–0.252 | ARI 0.082 | — | ARI 0.577 (28% noise) |
| **Hydra Atlas** (22,707, 38) | K=13, ARI 0.377, NMI 0.687, rF1 0.199 (1.81s / 8.76s) | K=37, ARI 0.611, NMI 0.823 (3.01s) | 0.367–0.617 | ARI 0.621 | ARI 0.611 (13.7s) | ARI 0.134 (52% noise) |
| **Human Pancreas*** (16,382, 14) | K=19, ARI 0.407, NMI 0.655, rF1 0.065 (1.77s / 4.82s) | K=31, ARI 0.296, NMI 0.665 (3.17s) | 0.158–0.411 | ARI 0.316 | ARI 0.314 (9.4s) | ARI 0.111 (43% noise) |
| **Human Lung*** (32,472, 17) | K=25, ARI 0.411, NMI 0.698, rF1 0.026 (2.75s / 13.71s) | K=41, ARI 0.427, NMI 0.734 (4.48s) | 0.224–0.484 | ARI 0.416 | ARI 0.387 (18.1s) | ARI 0.214 (40% noise) |
| **PBMC 3k*** (2,638, 8) | K=2, ARI 0.355, NMI 0.516, rF1 0.043 (0.23s / 0.32s) | K=8, ARI 0.928, NMI 0.901, rF1 0.929 (0.36s) | 0.141–0.928 | ARI 0.914 | ARI 0.937 (3.3s) | ARI 0.000 (100% noise) |
| **Paul15 Myeloid*** (2,730, 19) | K=2, ARI 0.131, NMI 0.345, rF1 0.018 (0.25s / 0.36s) | K=10, ARI 0.365, NMI 0.577 (0.39s) | 0.169–0.365 | ARI 0.335 | ARI 0.340 (4.3s) | ARI 0.238 (24% noise) |

### 4. Megascale Scaling (H100 GPU) & Online `predict()`
- **`atlas_1M_20cls_rare`** (`1,000,000 × 32`, 20 classes incl. 0.05% rare, well-separated blobs, `seed=77`): **`K = 20`, ARI `1.000`, 0.05% rare F1 `1.000`** (up from `K = 19`, rare F1 `0.011` in v0.4.1) in **`9.10 s`** (`4.36 GB VRAM`, **3/3 consecutive runs bit-identical**).
- **`atlas_10M_20cls_rare`** (`10,000,000 × 32`, 20 classes incl. 0.05% rare, well-separated blobs, `seed=77`): **`K = 20`, ARI `1.000`, 0.05% rare F1 `1.000`** (up from `K = 19`, rare F1 `0.005` in v0.4.1) in **`63.75 s`** (`4.36 GB VRAM`).
- **Online `predict()` on `mnist_70k`** (11,211 unseen queries, 2 held-out OOD digits): **`403,431` cells/s** (`0.028 s`), reference labels unchanged (`99.94%` self-prediction agreement), test ARI **`0.936`** (`NMI 0.927`), OOD novelty AUROC **`0.880`**, row-permutation ARI **`1.0000`**.
- **Online `predict()` on `hydra_22k`** (4,348 unseen queries, 2 held-out OOD types): **`543,862` cells/s** (`0.008 s`), reference labels unchanged (`100.00%` self-prediction agreement), test ARI **`0.353`** (`NMI 0.650`), OOD novelty AUROC **`0.894`**, row-permutation ARI **`1.0000`**.

---

## Honest Limitations & Tradeoffs

1. **Connected small-$n$ & extreme-minority conservatism (no bespoke rare rescue path):** While dropping phantom edges (`e_ij > 50`) recovers disconnected tiny clusters (`1,000σ` `N_B >= 20`, `atlas_1M`/`10M` `0.05%` rare class), any pair that remains connected in $W_1$ (`rare_extreme_50k` `25–100` cells vs `50,000` at `~6.8σ`; `5,000 vs 50` at `5–8σ`; `pbmc3k` `15` Megakaryocytes) must pass the quartile-tube (`q_tube = 0.25`) binomial valley test. At `q_tube = 0.25`, a cluster of `50` cells leaves `~6` points per fold inside the tube, which cannot reach $\alpha \sim 10^{-5}$ under the exact binomial distribution; FISSURE conservatively preserves the parent cluster intact rather than adding an uncalibrated heuristic override.
2. **Continuous differentiation trajectories & finite-width curved sheets (`paul15`, `Sheet`, `Swiss Roll`):** Because FISSURE requires an explicit held-out 1D density valley, smooth differentiation continua (`paul15`, `K = 2`, ARI `0.131`) are intentionally under-partitioned compared to modularity binning (`Leiden 1.0`, ARI `0.365`). On the corrected $\sqrt{\det g}$ area-uniform 50D saddle sheet, FISSURE passes `20/20` (`38/40` over 40 seeds); on 3D Swiss Roll `15k`, `11/12` (`21/24` fresh).
3. **Unintegrated multi-donor batches & oracle-tuned Leiden sweeps:** On unintegrated multi-donor scRNA-seq (`human_pancreas`, `human_lung`, `immune_33k`), genuine donor-to-donor batch gaps are certified as separate clusters unless batches are integrated first. FISSURE leads default Leiden `res=1.0` on `mnist_70k` (also exceeding the `0.2–5.0` sweep max `0.905`), `immune_33k`, `heart_60k`, and `human_pancreas`, while default Leiden leads on `fmnist_70k` (ARI `0.387` vs `0.381`, though FISSURE leads NMI `0.609` vs `0.604`), `hydra_22k`, `human_lung`, `pbmc3k`, and `paul15`. Note also that `immune_33k` rare F1 is `0.203` (down from `0.402` in v0.4.1) and `hydra_22k` rare F1 is `0.199` (down from `0.239`).
4. **Duplicate rows, resampling stability & CPU thread-count determinism:** Exact multi-fold duplicate rows or low-dimensional discrete integer data with heavy ties can appear in both folds of the split; deduplicate inputs before fitting if exact duplicates are expected. Repeated runs and random row permutations are bit-identical at a fixed device and thread count, while multithreaded CPU BLAS/Numba reduction order can cause minor boundary shifts across different thread counts. Resampling stability (`10×` random 99% subsamples on CPU): `pbmc3k` median ARI `0.580` (`0.355–0.583`), `human_pancreas` `0.411` (`0.368–0.431`), `hydra_22k` `0.335` (`0.286–0.410`), `heart_60k` `0.090` (`0.077–0.122`), `mnist_70k` `0.734` (`0.675–0.876`).
5. **CPU/GPU parity & megascale Voronoi scaling:** Up to `N = 75,000`, FISSURE uses exact $k$-NN on both CPU and GPU, giving **`1.0000`** CPU/GPU ARI parity on `17` of `18` benchmarks and `0.8937` on `heart_60k` (`K = 30` on both, from `float32` GPU vs CPU `k-NN` distance rounding on borderline pairs). Above `N = 150,000`, FISSURE switches to a documented memory/runtime Voronoi micro-quantization (`65,536` `float64`-accumulated centroids, `3` GPU / `2` CPU Lloyd passes) that scales to `10M` cells in `63.75 s` and `4.36 GB VRAM` (row-permutation ARI `1.0000` verified at `N = 160,000`). At `seed=77`, both `1M` and `10M` well-separated 20-class blobs recover the `0.05%` rare class (`K = 20, ARI = 1.000`); more heavily overlapping megascale rare populations and streaming `100M`-cell exact e-process certification remain future work.

---

## License & Citation

Released under the [MIT License](LICENSE). See [`CITATION.cff`](CITATION.cff) for citation metadata.
