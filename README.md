# FISSURE (v0.2.0)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/fissure/blob/main/paper/FISSURE.pdf)

**Parameter-Free Multiscale Statistical-Flow Hierarchical Clustering for Single-Cell and High-Dimensional Data**

FISSURE is a first-principles replacement for Leiden and Louvain clustering. Instead of optimizing a flat modularity objective with an arbitrary, hand-tuned `resolution` scalar, FISSURE builds a deterministic multiscale hierarchy via Markov-flow contraction and certifies every cluster boundary on a held-out sample split using nonparametric multiscale valley inference and self-calibrated isoperimetric conductance.

### What's New in v0.2.0
- **Symmetric Normalized Agglomerative Hierarchy (`W(A,B) / sqrt(vol_A * vol_B)`):** Eliminates asymmetric chip-by-chip boundary absorption of neighboring clusters during internal $S_1$ supernode tree construction, paired with nearest-centroid linkage for disconnected clades.
- **Self-Calibrated Opposite-Tail Quantile & Tail-Anchor Cheeger Ball Null:** Replaces ad-hoc MAD-ratio and conductance floors in Key 2 with bulk $B$'s own empirical extreme opposite-tail quantile $\frac{q_{1-p}(B) - \operatorname{med}(B)}{\Phi^{-1}(1-p)}$ and farthest Euclidean/spacing tail anchors — restoring the exact $1/2$ 1D continuum Cheeger factor while recovering **5/5** rare populations in `rare_extreme_50k` on both GPU and CPU (`ARI 0.973`, `Rare F1 0.963`, `1.000` CPU/GPU parity) and lifting `pbmc3k` to `K=5, ARI 0.750, Rare F1 0.938` (`+89.5 pp` on rare Megakaryocytes) with **10/10** Cauchy `N=10k` and **19/20** Cauchy `N=2k` null pass rates.
- **Adaptive 2-Hop / 1-Hop $S_1$-Frozen Seam Collar:** Retains full cores for mid-sized biological clusters within the canonical $6\,k_{\text{graph}}^2$ Moore budget (lifting `hydra_22k` ARI `0.424 -> 0.611`, `immune_33k` `0.311 -> 0.353`, `fmnist_70k` `0.433 -> 0.492`, `paul15` `0.145 -> 0.236`, `human_pancreas` `0.362 -> 0.371`, and `mnist_70k` `0.846 -> 0.869`) while preserving 1-hop flatness on large curved manifolds (`6/6` core nulls `K=1`). Tradeoffs vs. v0.1.0: `human_lung` ARI `0.401 -> 0.386` (NMI rose `0.704 -> 0.710`), `heart_60k` ARI `0.084 -> 0.081` (NMI rose `0.549 -> 0.569`, Rare F1 `0.189 -> 0.270`), and `mnist` online-transfer test ARI `0.959 -> 0.827` (`hydra` online test ARI rose `0.480 -> 0.575`).
- **Deeper Canonicalization, Exact CPU up to 75k & Deterministic Megascale CUDA:** Removed hardcoded Stage-2 split (`n_div >= 64`) and harmonic-polish (`K <= 512`) caps (adding sparse CSR diffusion polish for arbitrary $K > 512$), raised exact CPU $k$-NN up to `N <= 75k` (giving `0.952–1.000` CPU/GPU parity across all 18 benchmarks up to 70k), and upgraded CUDA Voronoi centroid reductions to `float64` (`3/3` bit-identical 1M runs at `ARI 1.000`, `0.05%` Rare F1 `1.000` in `8.2 s`; 10M in `45.3 s`).

---

## Why Replace Leiden & Louvain?

1. **Resolution Limit vs. Over-Splitting:** Modularity (`leidenalg` / `igraph` / Louvain) compares local edge density against a global $k_i k_j / (2m)$ null. At default resolution (`1.0`), resolving rare 0.05%–0.5% populations shatters large homogeneous clusters (`ARI = 0.006`), while lower resolutions merge rare populations.
2. **Null Calibration ($K = 1$ on Noise & Smooth Continua):** Because a $k$-NN graph on any smooth manifold or unimodal cloud is spatially localized, modularity-based methods (Leiden, Louvain, PhenoGraph) consistently hallucinate 7–53 fake clusters on pure Gaussian noise, heavy-tailed clouds, and continuous manifolds. HDBSCAN leaves 8–100% of points unassigned as `-1` noise on the same nulls.
3. **True Multi-Scale Hierarchy:** Biology is organized hierarchically (broad lineages $\to$ cell types $\to$ fine states), not as a single flat partition.
4. **Exact Determinism, Row-Order Invariance & Online Transfer:** FISSURE produces bit-for-bit identical labels across repeated runs and random row permutations (`ARI = 1.0000`), exposes a SciPy-compatible hierarchy `linkage_` with exact `cut(k)`, and transfers labels online to unseen cells via `predict(X_new)` without mutating fitted reference labels.

---

## Method Overview

FISSURE requires **zero `resolution` parameter**, **zero `min_cluster_size`**, and **zero pointwise density or intrinsic-dimension estimation**:

1. **Input Centering, Canonical Row Ordering & Stratified 2-Fold Split ($S_1 \sqcup S_2$):** Centers `X` in `float64`, sorts rows deterministically along exact full-data principal coordinates (top 3 PCs), and partitions cells by alternating parity into $S_1$ and $S_2$.
2. **Local-Shell Graph & Symmetric Markov-Flow Hierarchy (strictly on $S_1$):**
   - Connectivity degree $k_{\text{graph}} = \max(6, \min(N-1, \lceil 2 \ln N \rceil))$ with dimensionless inner-half median local-shell affinity $a_{ij} = \exp\!\big(-\frac{\max(0, d_{ij}^2-\rho_i^2)}{2\tau_i^2} - \frac{\max(0, d_{ij}^2-\rho_j^2)}{2\tau_j^2}\big)$.
   - Alternating top-half Markov-escape contraction (stopping once max single-neighbor escape $< 0.40$ and $K \le 512$) and 2-step synchronous Markov-flow boundary refinement, followed by an exact internal $S_1$ agglomerative tree using symmetric normalized conductance $W(A,B)/\sqrt{\operatorname{vol}(A)\operatorname{vol}(B)}$ (and nearest Euclidean centroid linkage when disconnected).
3. **Two-Key Held-Out Statistical Certification (on $S_2$):**
   - **Key 1 — Subspace & Intrinsic Arc-Length Valley Conjunction:** Fits the closed-form scale-equivariant Schäfer–Strimmer (2005) shrunk-correlation Fisher discriminant $w^*$ strictly on $S_1$ (using a strictly $S_1$-frozen 2-hop seam collar within $6\,k_{\text{graph}}^2$ and 1-hop above whenever both sides exceed $k_{\text{graph}}^2$ and $\phi_1 \ge 0.001$, mapping $S_2$ strictly via frozen `s2_to_s1`). Applies a one-sided separation guard (`< 0.20` cross-median overlap) and evaluates the scale-invariant exact-interior dyadic Dümbgen–Walther (2008) multiscale valley test on $S_2$ against a Monte-Carlo-calibrated $\text{Uniform}[0,1]$ critical value with unit-slope $\sqrt{\log(1/\alpha)}$ tail under nominal FWER $\alpha = 1/(\ln N)^2$, in conjunction with a deterministic Fiedler-ordered smooth intrinsic arc-length coordinate.
   - **Key 2 — Self-Calibrated Opposite-Tail & Cheeger Ball Null (Minority/Rare Populations):** For minority candidates ($n_{A,2} \ge 7, n_{B,2} \ge \max(4\,n_{A,2}, 10\,k_{\text{graph}})$, or strictly disconnected $n_{A,2} \ge 5$), normalizes separation against bulk $B$'s own empirical opposite-side tail quantile ($\text{sep}_B \ge \sqrt{2\ln N}$, $\text{sep}_{\text{sym}} \ge \sqrt{\ln N}$) and tests held-out escape conductance against $B$'s tail-anchored empirical Cheeger ball conductance profile ($\phi_A < \frac{1}{2}\min \Phi_B(|A|)$).
4. **Connected Top-Down Refinement & Full-$N$ Harmonic Polish:** Runs deterministic graph-connected Fiedler Cheeger sweep-cuts (pinned `v0`) and Marchenko–Pastur spiked-PC checks on all surviving leaves, followed by 3-step full-$N$ soft probability diffusion polish (dense for $K \le 512$, sparse CSR for arbitrary $K > 512$) and strictly monotone SciPy `linkage_` over the certified clusters (min-volume affinity with Ward-weighted centroid fallback for disconnected clades).
5. **Online `predict(X_new)` & Deterministic Megascale Mode ($N > 150\text{k}$):** Online assignment maps unseen cells via frozen local-shell neighbors without mutating reference labels (99.89%–99.95% self-prediction agreement) and computes dimensionless OOD novelty scores. Above $N = 150\text{k}$, deterministic 3-pass `float64`-accumulated unweighted Voronoi micro-quantization ($M \le 65{,}536$ centroids) scales cleanly to 10M+ cells.

---

## Constant & Implementation Audit

FISSURE eliminates all dataset-tuned clustering knobs (`resolution`, `min_cluster_size`, kernel bandwidth, intrinsic-dimension estimators). Below we separate derived statistical/geometric rules from engineering guardrails:

| Category | Quantity | Value / Rule | Rationale |
|---|---|---|---|
| **Statistical / Geometric** | Neighborhood degree $k_{\text{graph}}$ | $\max(6, \lceil 2\ln N \rceil)$ | $O(\ln N)$ random geometric graph connectivity scaling |
| **Statistical / Geometric** | Shrinkage $\lambda^*$ | Closed-form Schäfer–Strimmer (2005) | MSE-optimal correlation shrinkage; coordinate-scale equivariant |
| **Statistical / Geometric** | Valley critical quantile | 7-point MC $\text{Uniform}[0,1]$ $q_{99}(m)$ (+0.015/doubling above 4096) + $\sqrt{\log(1/\alpha)}$ tail | Dümbgen–Walther minimum-flank tail law; nominal FWER $\alpha = 1/(\ln N)^2$ (50/50 Stage 1/2, floor $M \ge N_1/k_{\text{graph}}$, Stage-2 divisor $12\,|Q|$) |
| **Statistical / Geometric** | Marchenko–Pastur spike edge | $(1 + \sqrt{D/n})^2 \hat{\sigma}_{\text{med}}^2$ | Random-matrix bulk upper edge (scans up to top 4 spikes) |
| **Statistical / Geometric** | Rare tail-calibrated separation | $\text{sep}_B \ge \sqrt{2\ln N},\; \text{sep}_{\text{sym}} \ge \sqrt{\ln N}$; $p_{\text{tail}} = \min(0.01, \max(3/n_B, 10^{-4}))$, $q_{10}(A)$ | Gaussian extreme-value maximum scaled by bulk $B$'s empirical opposite-tail quantile |
| **Statistical / Geometric** | Rare Cheeger conductance factor | $\phi_A < \frac{1}{2} \min \Phi_B(|A|)$ ($12$ tail/endpoint/degree balls, power-of-2 size cache) | Exact 1D continuum endpoint Cheeger factor ($1/2$) |
| **Guardrails / Compute** | Phase A contraction stop | Max single-neighbor escape $< 0.40$ & $K \le 512$ | Keeps metastable rare basins intact while bounding exact Phase B to $O(512^2)$ |
| **Guardrails / Compute** | Adaptive seam collar & guards | $\min(n_{A,1}, n_{B,1}) > k_{\text{graph}}^2$, $\phi_1 \ge 0.001$; 2-hop if $\le 6\,k_{\text{graph}}^2$, else 1-hop; enclosing overlap $< 0.20$; $\le 512$ Fisher subsample; top-3 multi-cluster pairs | Preserves mid-sized biological cores while keeping large curved manifolds locally flat and rejecting core-vs-annulus cuts |
| **Guardrails / Compute** | Arc-length conjunction | Side size $\ge 20$, total $\le 3000$, $K \in [3, 13]$ knots, $k_{\text{interp}} = 3$ | Bounds collar Fiedler `eigsh` cost (tol $10^{-4}$, maxiter 400) |
| **Guardrails / Compute** | Key 2 sample floors | $n_{A,2} \ge 7,\; n_{B,2} \ge \max(4\,n_{A,2}, 10\,k_{\text{graph}})$ (or disconnected $n_{A,2} \ge 5$) | Ensures bulk $B$ has sufficient size to calibrate its own tail & ball null |
| **Guardrails / Compute** | Stage 2 & polish | Leaf $n \ge 40$, $\text{lcc} \ge 0.75$, 3-step soft diffusion polish (dense/sparse, no $K$ cap), 3 canonical PCs | Prevents disconnected manifold chops without arbitrary split or cluster-count caps |
| **Guardrails / Compute** | $k$-NN / Megascale switches | Exact GPU $\le 100\text{k}$ (IVF $n_{\text{probe}}=16$ above); CPU `cKDTree` $D \le 8$, exact $\le 75\text{k}$ (IVF $n_{\text{probe}}=28$ above); Voronoi $M \le 65{,}536$ at $N > 150\text{k}$ | Exact CPU/GPU parity up to 75k and sub-minute 10M GPU scaling |

---

## Installation & Quickstart

```bash
pip install fissure-cluster
# Optional GPU acceleration (PyTorch CUDA) and AnnData support:
pip install "fissure-cluster[gpu,anndata]"
```

```python
from fissure import Fissure

model = Fissure(device="auto").fit(X)     # X: (N, D) array (e.g., PCA coordinates)
labels = model.labels_                   # Zero-parameter canonical flat partition
coarse = model.cut(n_clusters=5)         # Exact 5-cluster cut from model.linkage_

probs, novelty = model.predict_proba(X_new)
pred = model.predict(X_new)              # Online transfer (coarse IDs match cut(k)!)
```

### Drop-In Scanpy / AnnData Wrapper (HDF5 / `write_h5ad`-Safe, Zero Hard Dependency)

```python
import fissure

fissure.tl.fissure(adata)                      # Writes adata.obs["fissure"] & HDF5-safe adata.uns["fissure"]
adata.write_h5ad("clustered.h5ad")             # Round-trips cleanly with zero custom Python objects
fissure.tl.predict(adata_query, adata)         # Writes labels, confidence, and novelty scores
```

---

## Benchmark Summary

All timings below are warmed wall-clock measurements on an NVIDIA H100 80GB GPU and multi-core CPU against `leidenalg` (`RBConfigurationVertexPartition` across `res = 0.2, 0.5, 1.0, 2.0, 5.0`), `igraph` Louvain, `HDBSCAN` (`min_cluster_size=15`), and `PhenoGraph` (`k=30`). Raw verified JSON scorecards live in [`benchmarks/final_scorecard.json`](benchmarks/final_scorecard.json) and [`benchmarks/baselines_dev.json`](benchmarks/baselines_dev.json); [`benchmarks/run_benchmarks.py`](benchmarks/run_benchmarks.py) provides a standalone synthetic benchmark script covering the 6 null families plus rare-population and imbalanced-hierarchy stress tests. All displayed figures and tables use half-up rounding (`ROUND_HALF_UP`).

![Null Calibration and Resolution Limit](figures/fig1_null_and_resolution_limit.png)

### 1. Null Calibration (Truth $K = 1$, Zero Fake Clusters)

| Null Benchmark | FISSURE v0.2.0 (GPU / CPU) | Leiden (`res=1.0`) | Louvain | PhenoGraph | HDBSCAN (`mcs=15`) |
|---|---:|---:|---:|---:|---:|
| Isotropic 50D Gaussian (`10k`) | **1 (PASS, 0.41s / 1.62s)** | 36 | 33 | 16 | 0 (100% noise) |
| Anisotropic Power-Law 50D (`10k`) | **1 (PASS, 0.33s / 1.19s)** | 10 | 8 | 9 | 0 (100% noise) |
| Heavy-Tailed Student-$t_4$ (`10k`) | **1 (PASS, 0.42s / 1.32s)** | 9 | 9 | 7 | 0 (100% noise) |
| Swiss Roll 3D (`15k`) | **1 (PASS, 0.89s / 0.94s)** | 53 | 52 | 37 | 2 (8% noise) |
| Smooth 10-Harmonic Trajectory (`10k`) | **1 (PASS, 0.29s / 1.27s)** | 10 | 10 | 10 | 3 (97% noise) |
| Curved 2D Uniform Sheet (`10k`) | **1 (PASS, 0.30s / 1.24s)** | 12 | 10 | 12 | 4 (97% noise) |
| **1M-Cell 32D Gaussian (`1,000,000`)** | **1 (PASS, 8.46s GPU)** | — | — | — | — |
| **Pass Rate (6 Core Nulls)** | **6 / 6 (100%)** | **0 / 6** | **0 / 6** | **0 / 6** | **0 / 6** |

*(Multi-seed adversarial null & power sweeps on locked `v0.2.0`: **7/8** 2D standard Gaussians at $N=20\text{k}$, **19/20** 5D Cauchy `df=1` at $N=2\text{k}$, **10/10** 5D Cauchy `df=1` at $N=10\text{k}$, **19/20** 2D banana-shaped Gaussians at $N=3\text{k}$, **5/5** 10D uniform rings $S^1$, **10/10** 10D 8$\sigma$ bimodal Gaussians, and **10/10** 50D 5$\sigma$ bimodal Gaussians.)*

### 2. Resolution Limit & Multi-Scale Hierarchy Stress Tests

| Benchmark | Metric | FISSURE v0.2.0 (GPU & CPU) | Leiden (`res=1.0`) | Leiden (`res=0.2` oracle) | Louvain | HDBSCAN |
|---|---|---:|---:|---:|---:|---:|
| **`rare_extreme_50k`** (50k giant + five 0.05%–0.2% rare) | $K$ / ARI / Rare F1 / Giant Intact | **6 / 0.973 / 0.963 / 100%** | 11 / 0.006 / 0.939 / 24% | 6 / 0.990 / 0.986 / 100% | 13 / 0.004 / 0.968 / 17% | 2 / -0.001 / 0.113 / 71% (71% noise) |
| **`multiscale_imbalanced_40k`** (200× imbal., 3 levels*) | Leaf / Mid / Super ARI | **1.000 / 1.000 / 1.000** | 1.000 / — / — | 1.000 / — / — | 1.000 / — / — | 1.000 / — / — |
| **`hierarchical_tree_30k`** (3 $\to$ 12 $\to$ 60 tree*) | Leaf / Mid / Super ARI | **1.000 / 1.000 / 1.000** | 1.000 / — / — | 1.000 / — / — | 1.000 / — / — | 1.000 / — / — |

*\*Well-separated synthetic trees where all baselines also achieve 1.000 at the finest level; FISSURE additionally recovers exact 1.000 ARI at the true middle and coarse cuts via `model.cut(k)` without refitting. On `rare_extreme_50k`, FISSURE v0.2.0 recovers all 5/5 rare populations (`K=6`, `ARI = 0.973`, `Rare F1 = 0.963`, giant 100% intact) identically on both GPU and CPU (`1.000` parity) with zero tuning, while default Leiden (`res=1.0`) shatters the giant (`ARI = 0.006`) and oracle-tuned Leiden (`res=0.2`) reaches `0.990 / 0.986`.*

### 3. Real High-Dimensional & Single-Cell Benchmarks

*(The four datasets marked `v0.1.0 hold-out` were sealed during v0.1.0 development; `pbmc3k`, `paul15`, and `human_lung` were subsequently examined when diagnosing the v0.2.0 rare-cluster and collar upgrades.)*

![Real and Single-Cell Benchmarks](figures/fig2_benchmarks_and_blind_eval.png)

| Dataset ($N$, true $K$) | FISSURE v0.2.0 (0 params) | Leiden `res=1.0` | Leiden `0.2–5.0` ARI range | Louvain | PhenoGraph | HDBSCAN (`mcs=15`) |
|---|---|---|---|---|---|---|
| `mnist_70k` (70,000, 10) | K=13 · ARI 0.869 · NMI 0.890 (4.53s GPU / 46.47s CPU) | ARI 0.850 · NMI 0.886 (10.97s) | 0.262–0.905 | ARI 0.785 | — | ARI 0.052 (83% noise) |
| `fmnist_70k` (70,000, 10) | K=14 · ARI 0.492 · NMI 0.637 (7.40s GPU / 48.40s CPU) | ARI 0.387 · NMI 0.604 (10.31s) | 0.142–0.467 | ARI 0.412 | — | ARI 0.026 (35% noise) |
| `immune_33k` (33,506, 16) | K=45 · ARI 0.353 · NMI 0.653 · rF1 0.715 (2.63s GPU / 12.46s CPU) | ARI 0.282 · NMI 0.639 (5.01s) | 0.168–0.386 | ARI 0.298 | ARI 0.318 (18.5s) | ARI 0.269 (36% noise) |
| `heart_60k` (60,668, 66) | K=39 · ARI 0.081 · NMI 0.569 · rF1 0.269 (5.33s GPU / 32.99s CPU) | ARI 0.081 · NMI 0.563 (8.31s) | 0.039–0.252 | ARI 0.082 | — | ARI 0.577 (28% noise) |
| `hydra_22k` (22,707, 38) | K=28 · ARI 0.611 · NMI 0.818 · rF1 0.458 (2.78s GPU / 7.42s CPU) | ARI 0.611 · NMI 0.823 (3.01s) | 0.367–0.617 | ARI 0.621 | ARI 0.611 (13.7s) | ARI 0.134 (52% noise) |
| `human_pancreas` *(v0.1.0 hold-out)* (16,382, 14) | K=27 · ARI 0.371 · NMI 0.683 · rF1 0.425 (1.52s GPU / 4.71s CPU) | ARI 0.296 · NMI 0.665 (3.17s) | 0.158–0.411 | ARI 0.316 | ARI 0.314 (9.4s) | ARI 0.111 (43% noise) |
| `human_lung` *(v0.1.0 hold-out)* (32,472, 17) | K=51 · ARI 0.386 · NMI 0.710 · rF1 0.103 (3.51s GPU / 13.36s CPU) | ARI 0.427 · NMI 0.734 (4.48s) | 0.224–0.484 | ARI 0.416 | ARI 0.387 (18.1s) | ARI 0.214 (40% noise) |
| `pbmc3k` *(v0.1.0 hold-out)* (2,638, 8) | K=5 · ARI 0.750 · NMI 0.794 · rF1 0.938 (0.20s GPU / 0.29s CPU) | ARI 0.928 · NMI 0.901 (0.36s) | 0.141–0.928 | ARI 0.914 | ARI 0.937 (3.3s) | ARI 0.000 (100% noise) |
| `paul15` *(v0.1.0 hold-out)* (2,730, 19) | K=3 · ARI 0.236 · NMI 0.473 · rF1 0.031 (0.29s GPU / 0.38s CPU) | ARI 0.365 · NMI 0.577 (0.39s) | 0.169–0.365 | ARI 0.335 | ARI 0.340 (4.3s) | ARI 0.238 (24% noise) |

### 4. Scaling to 10 Million Cells & Online Transfer

| Benchmark | Cells ($N$) | Time (H100) | Peak VRAM | Verified Result |
|---|---:|---:|---:|---|
| 32D Gaussian Null (`null_1M_32d`) | 1,000,000 | 8.46 s | 4.46 GB | **$K = 1$ (PASS)** |
| 20-Class Separated Blobs + 0.05% Rare (`atlas_1M`) | 1,000,000 | 8.22 s | 4.46 GB | **$K = 20$, ARI `1.000`, Rare F1 `1.000` (3/3 bit-identical)** |
| 20-Class Separated Blobs + 0.05% Rare (`atlas_10M`) | 10,000,000 | 45.25 s | 5.68 GB | **$K = 20$, ARI `1.000`, Rare F1 `1.000`** |
| Online `predict()` (`mnist_70k`, 20% of 8 in-dist. classes) | 11,211 queries | 0.028 s | — | **408,395 cells/s · ref unchanged · self-match 99.89% · test ARI `0.827` · OOD AUROC `0.878`** |
| Online `predict()` (`hydra_22k`, 20% of in-dist. classes) | 4,348 queries | 0.008 s | — | **576,490 cells/s · ref unchanged · self-match 99.95% · test ARI `0.575` · OOD AUROC `0.902`** |

---

## Honest Limitations & Tradeoffs

1. **Continuous Differentiation Trajectories (`paul15`):** When reference annotations subdivide a smooth, valley-free differentiation continuum into many pseudotime bins (e.g., Paul15's 19 myeloid progenitor states), FISSURE intentionally keeps continuous arms unsplit (`K = 3`, `ARI = 0.236`, `NMI = 0.473`) rather than carving arbitrary boundaries. Pair FISSURE with a dedicated trajectory/pseudotime method for continuous state progressions.
2. **Comparison Against Tuned Baselines & Multi-Donor Atlases:** Without tuning, FISSURE beats default Leiden (`res=1.0`) on ARI across `mnist_70k`, `fmnist_70k`, `immune_33k`, and `human_pancreas`, matches it on `hydra_22k` (`0.611 vs 0.611`) and `heart_60k` (`0.081 vs 0.081`), and trails default Leiden on `pbmc3k` (`0.750 vs 0.928`, though FISSURE leads on rare-type F1 `0.938 vs 0.929`), `human_lung` (`0.386 vs 0.427`, where unintegrated multi-donor batch valleys yield `K=51`), and `paul15` (`0.236 vs 0.365`). When ground-truth resolution is known in advance, an oracle Leiden sweep (`0.2–5.0`) still outperforms zero-parameter FISSURE on 8 of the 9 real datasets (all except `fmnist_70k`).
3. **Exact Duplicate Rows:** Because the stratified split assigns alternating sorted rows to $S_1$ and $S_2$, heavily replicated exact rows (e.g., 4× duplicated points) place identical copies in both folds and void the held-out null guarantee; deduplicate exact copies before fitting.
4. **Concentric / Zero-Mean-Shift Shells ($\mu_A = \mu_B$):** Key 1 relies on a linear Fisher axis plus a one-sided separation guard and therefore intentionally does not split concentric shells sharing the same centroid.
5. **Megascale Unweighted Voronoi Approximation ($N > 150\text{k}$):** Above $150\text{k}$ cells, FISSURE compresses points into $M \le 65{,}536$ unweighted Voronoi micro-centroids. While this deterministically recovers 0.05% rare populations (`500` cells in 1M, `5,000` in 10M) in `8.2 s – 45.3 s` on H100, ultra-tiny absolute-count populations ($\ll 0.01\%$ of $N$) can be absorbed into nearby Voronoi cells.
6. **CPU vs. GPU Speed & Parity:** Exact parallel Numba $k$-NN runs on CPU up to `N = 75,000`, giving `0.952–1.000` CPU/GPU parity across all 18 benchmarks (including `1.000` parity and 5/5 rare recovery on `rare_extreme_50k`), while CUDA GPU delivers `6.2×–10.2×` speedups on 50k–70k datasets (`1.1×–10.2×` across all 18 benchmarks).

---

## License & Citation

MIT License. See [`LICENSE`](LICENSE) and [`CITATION.cff`](CITATION.cff).
