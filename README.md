# FISSURE

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/fissure/blob/main/paper/FISSURE.pdf)

**Parameter-Free Multiscale Statistical-Flow Hierarchical Clustering for Single-Cell and High-Dimensional Data**

FISSURE is a first-principles replacement for Leiden and Louvain clustering. Instead of optimizing a flat modularity objective with an arbitrary, hand-tuned `resolution` scalar, FISSURE builds a deterministic multiscale hierarchy via Markov-flow contraction and certifies every cluster boundary on a held-out sample split using nonparametric multiscale valley inference and self-calibrated isoperimetric conductance.

---

## Why Replace Leiden & Louvain?

1. **Resolution Limit vs. Over-Splitting:** Modularity (`leidenalg` / `igraph` / Louvain) compares local edge density against a global $k_i k_j / (2m)$ null. At a single resolution setting, resolving rare 0.05%–0.5% populations typically shatters large homogeneous clusters, while keeping large clusters intact merges rare populations.
2. **Null Calibration ($K = 1$ on Noise & Smooth Continua):** Because a $k$-NN graph on any smooth manifold or unimodal cloud is spatially localized, modularity-based methods (Leiden, Louvain, PhenoGraph) consistently hallucinate 7–53 fake clusters on pure Gaussian noise, heavy-tailed clouds, and continuous manifolds. HDBSCAN leaves 8–100% of points unassigned as `-1` noise on the same nulls.
3. **True Multi-Scale Hierarchy:** Biology is organized hierarchically (broad lineages $\to$ cell types $\to$ fine states), not as a single flat partition.
4. **Exact Determinism, Row-Order Invariance & Online Transfer:** FISSURE produces bit-for-bit identical labels across repeated runs and random row permutations (`ARI = 1.0000`), exposes a SciPy-compatible hierarchy `linkage_` with exact `cut(k)`, and transfers labels online to unseen cells via `predict(X_new)` without mutating fitted reference labels.

---

## Method Overview

FISSURE requires **zero `resolution` parameter**, **zero `min_cluster_size`**, and **zero pointwise density or intrinsic-dimension estimation**:

1. **Input Centering, Canonical Row Ordering & Stratified 2-Fold Split ($S_1 \sqcup S_2$):** Centers `X` in `float64` (eliminating `float32` shift cancellation), sorts rows deterministically along exact full-data principal coordinates (guaranteeing bit-for-bit determinism and exact row-order invariance), and partitions cells by alternating rank parity into $S_1$ and $S_2$.
2. **Local-Shell Graph & Markov-Flow Hierarchy (strictly on $S_1$):**
   - Connectivity degree $k_{\text{graph}} = \max(6, \min(N-1, \lceil 2 \ln N \rceil))$ with dimensionless inner-half median local-shell affinity $a_{ij} = \exp\!\big(-\frac{\max(0, d_{ij}^2-\rho_i^2)}{2\tau_i^2} - \frac{\max(0, d_{ij}^2-\rho_j^2)}{2\tau_j^2}\big)$.
   - Alternating top-half Markov-escape contraction (stopping once max single-neighbor escape $< 0.40$ and $K \le 512$) and 2-step synchronous Markov-flow boundary refinement, followed by an exact greedy Markov-escape agglomerative tree over the resulting $K_m$ supernodes.
3. **Two-Key Held-Out Statistical Certification (on $S_2$):**
   - **Key 1 — Subspace & Intrinsic Arc-Length Valley Conjunction:** Fits the closed-form scale-equivariant Schäfer–Strimmer (2005) shrunk-correlation Fisher discriminant $w^*$ strictly on $S_1$ (restricting to an $S_1$-frozen 1-hop seam collar when both sides exceed $k_{\text{graph}}^2$ and $S_1$ interface conductance $\phi_1 \ge 0.001$, mapping $S_2$ points strictly via the frozen 1-NN map `s2_to_s1` with zero $S_2 \to S_1$ gating). Applies a one-sided separation guard (preventing core-vs-annulus cuts) and evaluates the scale-invariant exact-interior dyadic Dümbgen–Walther (2008) multiscale valley test on $S_2$ against a Monte-Carlo-calibrated $\text{Uniform}[0,1]$ critical value with unit-slope $\sqrt{\log(1/\alpha)}$ tail under FWER $\alpha = 1/(\ln N)^2$. Conjunction with a deterministic Fiedler-ordered anti-chord-shortening smooth intrinsic arc-length coordinate removes $\sec(\theta)$ bending artifacts on curved manifolds.
   - **Key 2 — Self-Calibrated Isoperimetric Conductance (Rare Populations):** For compact minority candidates ($n_{A,2} \ge 7$, $n_{B,2} \ge 20\,n_{A,2}$, symmetric robust MAD separation $\ge \sqrt{2\ln N}$, and $\text{MAD}_A \le 1.5\,\text{MAD}_B$), compares held-out escape conductance $\phi_A$ on $W_2$ against bulk $B$'s own empirical Cheeger ball conductance profile $\Phi_B(|A|)$ ($\phi_A < 0.35\,\min \Phi_B(|A|)$).
4. **Connected Top-Down Refinement & Full-$N$ Polish:** Always runs deterministic graph-connected Fiedler Cheeger sweep-cuts (pinned `v0`) and Marchenko–Pastur spiked-PC checks on every surviving leaf (even when Phase A contracts to $K_m = 1$), followed by 3-step full-$N$ Markov-flow polish and strictly monotone `linkage_`.
5. **Online `predict(X_new)` & Megascale Voronoi Mode ($N > 150\text{k}$):** Online assignment maps unseen cells via frozen local-shell neighbors without mutating reference labels (99.97%–99.98% self-prediction agreement) and computes dimensionless OOD novelty scores. Above $N = 150\text{k}$, FISSURE applies deterministic 3-pass unweighted Voronoi micro-quantization ($M \le 65{,}536$ centroids) before running the core solver, scaling cleanly to 10M+ cells.

---

## Constant & Implementation Audit

FISSURE eliminates all dataset-tuned clustering knobs (`resolution`, `min_cluster_size`, kernel bandwidth, intrinsic-dimension estimators). For transparency, we separate derived statistical/geometric rules from engineering guardrails:

| Category | Quantity | Value / Rule | Rationale |
|---|---|---|---|
| **Statistical / Geometric** | Neighborhood degree $k_{\text{graph}}$ | $\max(6, \lceil 2\ln N \rceil)$ | $O(\ln N)$ random geometric graph connectivity scaling |
| **Statistical / Geometric** | Shrinkage $\lambda^*$ | Closed-form Schäfer–Strimmer (2005) | MSE-optimal correlation shrinkage; coordinate-scale equivariant |
| **Statistical / Geometric** | Valley critical quantile | 7-point MC $\text{Uniform}[0,1]$ $q_{99}(m)$ + $\sqrt{\log(1/\alpha)}$ tail | Dümbgen–Walther minimum-flank tail law; FWER $\alpha = 1/(\ln N)^2$ (50/50 Stage 1/2 split) |
| **Statistical / Geometric** | Marchenko–Pastur spike edge | $(1 + \sqrt{D/n})^2 \hat{\sigma}_{\text{med}}^2$ | Random-matrix bulk upper edge (scans up to top 4 spikes) |
| **Statistical / Geometric** | Rare separation floor | $\sqrt{2\ln N}$ (symmetric MAD) | Gaussian extreme-value maximum order statistic |
| **Guardrails / Compute** | Phase A contraction stop | Max single-neighbor escape $< 0.40$ & $K \le 512$ | Keeps metastable rare basins intact while capping exact Phase B at $O(512^2)$ |
| **Guardrails / Compute** | 1-hop seam collar trigger | $\min(n_{A,1}, n_{B,1}) > k_{\text{graph}}^2$, $\phi_1 \ge 0.001$, $\ge 10$ nodes/side | Keeps curved-manifold seams locally flat while preventing stray-bridge truncation |
| **Guardrails / Compute** | Arc-length conjunction | Collar size $\in [72, 3000]$, $K \in [3, 13]$ knots, $k_{\text{interp}} = 3$ | Bounds collar Fiedler `eigsh` cost (tol $10^{-4}$, maxiter 400) |
| **Guardrails / Compute** | Key 2 rare bounds | $n_{A,2} \ge 7$, $n_{B,2} \ge 20\,n_{A,2}$, $\text{MAD}_A \le 1.5\,\text{MAD}_B$, $\phi_A < 0.35\,\min\Phi_B$ ($9$ balls) | Rejects heavy-tailed Cauchy outlier dust while retaining compact rare modes |
| **Guardrails / Compute** | Stage 2 & polish limits | Leaf $n \ge 40$, $\text{lcc} \ge 0.75$, max 64 splits, 3-step polish ($K \le 512$) | Prevents disconnected manifold chops and caps worst-case runtime |
| **Guardrails / Compute** | $k$-NN / Megascale switches | Exact GPU $\le 100\text{k}$ (IVF $n_{\text{probe}}=16$ above); CPU `cKDTree` $D \le 8$, exact $\le 36\text{k}$ (IVF $n_{\text{probe}}=28$ above); Voronoi $M \le 65{,}536$ at $N > 150\text{k}$ | Balances exactness and sub-minute 10M GPU scaling |

---

## Installation & Quickstart

```bash
pip install -e .
# Optional GPU acceleration (PyTorch CUDA) and AnnData support:
pip install -e ".[gpu,anndata]"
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

All timings below are warmed wall-clock measurements on an NVIDIA H100 80GB GPU and multi-core CPU against `leidenalg` (`RBConfigurationVertexPartition` across `res = 0.2, 0.5, 1.0, 2.0, 5.0`), `igraph` Louvain, `HDBSCAN` (`min_cluster_size=15`), and `PhenoGraph` (`k=30`). Raw verified JSON scorecards live in [`benchmarks/final_scorecard.json`](benchmarks/final_scorecard.json) and [`benchmarks/baselines_dev.json`](benchmarks/baselines_dev.json), and [`benchmarks/run_benchmarks.py`](benchmarks/run_benchmarks.py) reproduces the synthetic and evaluation protocol.

![Null Calibration and Resolution Limit](figures/fig1_null_and_resolution_limit.png)

### 1. Null Calibration (Truth $K = 1$, Zero Fake Clusters)

| Null Benchmark | FISSURE (GPU / CPU) | Leiden (`res=1.0`) | Louvain | PhenoGraph | HDBSCAN (`mcs=15`) |
|---|---:|---:|---:|---:|---:|
| Isotropic 50D Gaussian (`10k`) | **1 (PASS, 0.42s / 1.64s)** | 36 | 33 | 16 | 0 (100% noise) |
| Anisotropic Power-Law 50D (`10k`) | **1 (PASS, 0.29s / 1.10s)** | 10 | 8 | 9 | 0 (100% noise) |
| Heavy-Tailed Student-$t_4$ (`10k`) | **1 (PASS, 0.38s / 1.25s)** | 9 | 9 | 7 | 0 (100% noise) |
| Swiss Roll 3D (`15k`) | **1 (PASS, 0.75s / 0.81s)** | 53 | 52 | 37 | 2 (8% noise) |
| Smooth 10-Harmonic Trajectory (`10k`) | **1 (PASS, 0.25s / 1.31s)** | 10 | 10 | 10 | 3 (97% noise) |
| Curved 2D Uniform Sheet (`10k`) | **1 (PASS, 0.28s / 1.14s)** | 12 | 10 | 12 | 4 (97% noise) |
| **1M-Cell 32D Gaussian (`1,000,000`)** | **1 (PASS, 8.92s GPU)** | — | — | — | — |
| **Pass Rate (6 Core Nulls)** | **6 / 6 (100%)** | **0 / 6** | **0 / 6** | **0 / 6** | **0 / 6** |

*(Multi-seed adversarial null sweeps on the locked release also confirm $K=1$ on **8/8** 2D standard Gaussians at $N=20\text{k}$, **20/20** 5D Cauchy `df=1` at $N=2\text{k}$, **20/20** 2D banana-shaped Gaussians at $N=3\text{k}$, and **10/10** power on both 8$\sigma$ 10D and 5$\sigma$ 50D bimodal Gaussians.)*

### 2. Resolution Limit & Multi-Scale Hierarchy Stress Tests

| Benchmark | Metric | FISSURE (0 params) | Leiden (`res=1.0`) | Leiden (`res=0.2` oracle) | Louvain | HDBSCAN |
|---|---|---:|---:|---:|---:|---:|
| **`rare_extreme_50k`** (50k giant + five 0.05%–0.2% rare) | $K$ / ARI / Rare F1 / Giant Intact | **5 / 0.908 / 0.776 / 100%** | 11 / 0.006 / 0.939 / 24% | 6 / 0.990 / 0.986 / 100% | 13 / 0.004 / 0.968 / 17% | 2 / -0.001 / 0.113 / 71% (71% noise) |
| **`multiscale_imbalanced_40k`** (200× imbal., 3 levels*) | Leaf / Mid / Super ARI | **1.000 / 1.000 / 1.000** | 1.000 / — / — | 1.000 / — / — | 1.000 / — / — | 1.000 / — / — |
| **`hierarchical_tree_30k`** (3 $\to$ 12 $\to$ 60 tree*) | Leaf / Mid / Super ARI | **1.000 / 1.000 / 1.000** | 1.000 / — / — | 1.000 / — / — | 1.000 / — / — | 1.000 / — / — |

*\*Well-separated synthetic trees where all baselines also achieve 1.000 at the finest level; FISSURE additionally recovers exact 1.000 ARI at the true middle and coarse cuts via `model.cut(k)` without refitting. Note that oracle-tuned Leiden (`res=0.2`) achieves higher rare F1 (0.986) on `rare_extreme_50k` when its resolution is hand-selected for that dataset, whereas default Leiden (`res=1.0`) shatters the giant population (`ARI = 0.006`).*

### 3. Real High-Dimensional, Single-Cell & Sealed Blind Held-Out Benchmarks

![Real and Blind Single-Cell Benchmarks](figures/fig2_benchmarks_and_blind_eval.png)

| Dataset ($N$, true $K$) | FISSURE (0 params) | Leiden `res=1.0` | Leiden `0.2–5.0` ARI range | Louvain | PhenoGraph | HDBSCAN (`mcs=15`) |
|---|---|---|---|---|---|---|
| `mnist_70k` (70,000, 10) | K=9 · ARI **0.846** · NMI **0.901** (4.35s GPU / 27.70s CPU) | ARI 0.850 · NMI 0.886 (10.96s) | 0.262–0.905 | ARI 0.785 | — | ARI 0.052 (83% noise) |
| `fmnist_70k` (70,000, 10) | K=8 · ARI **0.433** · NMI **0.652** (4.17s GPU / 24.99s CPU) | ARI 0.387 · NMI 0.604 (10.31s) | 0.142–0.467 | ARI 0.412 | — | ARI 0.026 (35% noise) |
| `immune_33k` (33,506, 16) | K=38 · ARI **0.311** · NMI **0.629** (2.61s GPU / 12.43s CPU) | ARI 0.282 · NMI 0.639 (5.01s) | 0.168–0.386 | ARI 0.298 | ARI 0.318 (18.5s) | ARI 0.269 (36% noise) |
| `heart_60k` (60,668, 66) | K=32 · ARI **0.084** · NMI **0.549** (4.53s GPU / 19.96s CPU) | ARI 0.081 · NMI 0.563 (8.31s) | 0.038–0.252 | ARI 0.082 | — | ARI 0.577 (28% noise) |
| `hydra_22k` (22,707, 38) | K=22 · ARI **0.424** · NMI **0.749** (1.94s GPU / 6.57s CPU) | ARI 0.611 · NMI 0.823 (3.01s) | 0.367–0.617 | ARI 0.621 | ARI 0.611 (13.7s) | ARI 0.134 (52% noise) |
| **Blind: `human_pancreas`** (16,382, 14) | K=27 · ARI **0.362** · NMI **0.669** (1.35s GPU / 4.12s CPU) | ARI 0.296 · NMI 0.665 (3.17s) | 0.158–0.411 | ARI 0.316 | ARI 0.314 (9.4s) | ARI 0.111 (43% noise) |
| **Blind: `human_lung`** (32,472, 17) | K=37 · ARI **0.401** · NMI **0.704** (2.79s GPU / 11.68s CPU) | ARI 0.427 · NMI 0.734 (4.48s) | 0.224–0.484 | ARI 0.416 | ARI 0.387 (18.1s) | ARI 0.213 (40% noise) |
| **Blind: `pbmc3k`** (2,638, 8) | K=3 · ARI **0.582** · NMI **0.716** (0.13s GPU / 0.20s CPU) | ARI 0.928 · NMI 0.901 (0.36s) | 0.141–0.928 | ARI 0.914 | ARI 0.937 (3.3s) | ARI 0.000 (100% noise) |
| **Blind: `paul15`** (2,730, 19) | K=2 · ARI **0.145** · NMI **0.369** (0.21s GPU / 0.27s CPU) | ARI 0.364 · NMI 0.577 (0.39s) | 0.169–0.364 | ARI 0.335 | ARI 0.340 (4.3s) | ARI 0.238 (24% noise) |

### 4. Scaling to 10 Million Cells & Online Transfer

| Benchmark | Cells ($N$) | Time (H100) | Peak VRAM | Verified Result |
|---|---:|---:|---:|---|
| 32D Gaussian Null (`null_1M_32d`) | 1,000,000 | 8.92 s | 4.45 GB | **$K = 1$ (PASS)** |
| 20-Class Separated Blobs + 0.05% Rare (`atlas_1M`) | 1,000,000 | 8.82 s | 4.45 GB | **$K = 20$, ARI `1.000`, Rare F1 `1.000`** |
| 20-Class Separated Blobs + 0.05% Rare (`atlas_10M`) | 10,000,000 | 47.03 s | 5.67 GB | **$K = 20$, ARI `1.000`, Rare F1 `1.000`** |
| Online `predict()` (`mnist_70k`, 20% of 8 in-dist. classes) | 11,211 queries | 0.028 s | — | **403,794 cells/s · ref unchanged · self-match 99.97% · test ARI `0.959` · OOD AUROC `0.878`** |
| Online `predict()` (`hydra_22k`, 20% of in-dist. classes) | 4,348 queries | 0.008 s | — | **559,853 cells/s · ref unchanged · self-match 99.98% · test ARI `0.480` · OOD AUROC `0.901`** |

---

## Honest Limitations & Tradeoffs

1. **Continuous Differentiation Trajectories (`paul15`, `hydra_22k` spatial gradients):** When reference annotations subdivide a smooth, valley-free differentiation continuum into pseudotime bins (e.g., Paul15 myeloid progenitors or Hydra body-column stem-to-foot/head gradients), FISSURE intentionally keeps continuous trajectories unsplit rather than carving arbitrary boundaries. Pair FISSURE with a dedicated trajectory/pseudotime method when analyzing continuous progressions.
2. **Small-$N$ Subtype Power & Compactness Tradeoff (`pbmc3k`, $N = 2{,}638$; `rare_extreme_50k` 0.05%):** Because FISSURE splits $N$ into $S_1 \sqcup S_2$ for held-out testing and enforces strict heavy-tail/Cauchy null protection (`MAD_A <= 1.5 * MAD_B`, `phi_A < 0.35 * min Phi_B`), very small or high-variance minority populations (e.g., 15 Megakaryocytes in 2.6k PBMCs, or 1 of 5 ultra-rare 0.08% populations inside a 50k giant) can be merged into their parent lineage. On real atlases, an oracle resolution sweep of Leiden (`res = 0.2..5.0`) still outperforms zero-parameter FISSURE on several datasets when ground-truth granularity is known in advance.
3. **Concentric / Zero-Mean-Shift Shells ($\mu_A = \mu_B$):** Key 1 relies on a linear Fisher axis plus a one-sided separation guard and therefore intentionally does not split concentric shells sharing the same centroid.
4. **Megascale Unweighted Voronoi Approximation ($N > 150\text{k}$):** Above $150\text{k}$ cells, FISSURE compresses points into $M \le 65{,}536$ unweighted Voronoi micro-centroids. While this recovers 0.05% rare populations (`500` cells in 1M, `5,000` in 10M) cleanly in 8.8s–47.0s on H100, ultra-tiny absolute-count populations ($\ll 0.01\%$ of $N$, e.g., 60 cells in 1M) can be absorbed into nearby Voronoi cells.
5. **CPU vs. GPU Speed & IVF Parity:** On CPU at $N \le 36\text{k}$, exact parallel Numba $k$-NN achieves `1.000` GPU/CPU parity. Above $36\text{k}$ on CPU (and above $100\text{k}$ on GPU), Voronoi-IVF introduces minor approximation differences (CPU/GPU parity `0.930–0.994` on 50k–70k datasets) and GPU delivers 3.6×–6.4× speedups over CPU.

---

## License & Citation

MIT License. See [`LICENSE`](LICENSE) and [`CITATION.cff`](CITATION.cff).
