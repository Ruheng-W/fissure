# FISSURE (v0.6.0)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF%20(v0.1.0%20preprint)-b31b1b.svg)](paper/FISSURE.pdf)

**Zero-Tuning Multiscale Statistical-Flow Hierarchical Clustering for Single-Cell and High-Dimensional Data**

https://github.com/user-attachments/assets/eb591444-1c54-4f03-8ede-07876bb745b8

*FISSURE v0.1.0 — Twenty-five in a crowd (4:49 explainer; [full 1080p60 master MP4](https://github.com/openevidence/fissure/releases/download/v0.4.1/FISSURE_explainer_1080p60.mp4)). Recorded on v0.1.0; the 35% conductance shortcut shown was removed in later versions.*

FISSURE is a zero-tuning-knob replacement for Leiden and Louvain clustering. Instead of optimizing modularity at a hand-picked `resolution`, it builds a deterministic binary hierarchy on one half of the data and keeps a split only when the other, held-out half shows a real density valley between the two sides.

## Why FISSURE?

- **No hallucinated clusters.** Leiden, Louvain and PhenoGraph report 7–53 spurious clusters on unimodal nulls, and HDBSCAN drops up to 100% of points as noise. FISSURE returns K = 1.
- **No resolution limit.** At the default `resolution=1.0`, Leiden shatters the 50k-cell giant in `rare_extreme_50k` (K = 11, ARI 0.006). FISSURE keeps it 100% intact.
- **Deterministic.** Results are bit-identical across repeated runs and random row permutations at a fixed device and thread count.
- **Online transfer.** `predict()` labels new cells at 403k–543k cells/s without changing reference labels, and scores out-of-distribution novelty.

## How it works

1. **Canonical input.** Rows are centered in float64, ordered by full-data principal coordinates, and split 50/50 by a fixed hash into halves S₁ and S₂.
2. **Hierarchy on S₁.** A local-shell k-NN affinity graph is contracted into a complete binary tree with the reducible Paris criterion:

$$
\gamma^{\ast}(A, B) = \frac{V \cdot W(A, B)}{\text{vol}(A) \cdot \text{vol}(B)}
$$

3. **Valley test on S₂.** Each candidate split is projected onto a Fisher discriminant (and, for connected pairs, a principal curve) fit on S₁. An exact binomial unimodality test on S₂ certifies the split.
4. **One tree, many cuts.** `linkage_` is SciPy-compatible, `cut(k)` returns exactly k clusters, and above 150,000 rows a Voronoi coarsening path scales to 10M cells.

## What's new in v0.6.0

- **Phantom-edge removal:** tiny, well-separated clusters are no longer absorbed. On the 1M- and 10M-cell 20-class atlases (0.05% rarest group), recovery rises from 0/8 seeds in v0.4.1 to 7/8 seeds at 1M (K = 20, ARI 1.000, rare F1 1.000 on 7/8 seeds; K = 19 on 1/8 seeds where the 50/50 Voronoi centroid split drops one fold below the minimum size).
- **Fermat-geodesic principal curve** replaces the spectral Fiedler vector: no ARPACK failures, and closed loops are fixed (10D ring 0/5 → 20/20).
- **Exact Paris hierarchy** via a nearest-neighbor chain: 2D and 3D Gaussian null pass rates reach 39/40 and 40/40 at N = 20k.
- **Real-data gains:** MNIST ARI 0.798 → 0.913, and warmed H100 runtimes are 1.22×–2.74× faster across nine 22k–70k datasets.
- **Tradeoffs:** Fashion-MNIST ARI 0.419 → 0.381 and `immune_33k` rare F1 0.402 → 0.203. Full notes in [CHANGELOG.md](CHANGELOG.md).

## Installation

```bash
pip install fissure-cluster            # CPU (NumPy + SciPy + Numba)
pip install "fissure-cluster[gpu]"     # + PyTorch CUDA acceleration
pip install "fissure-cluster[anndata]" # + Scanpy / AnnData drop-in wrapper
```

## Quick start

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

Drop-in replacement for `sc.tl.leiden`:

```python
import fissure

fissure.tl.fissure(adata)                      # Uses adata.obsm["X_pca"] automatically
adata.write_h5ad("clustered.h5ad")             # Strictly HDF5-serializable metadata
fissure.tl.predict(adata_query, adata)         # Works before or after write_h5ad / read_h5ad
```

## Benchmarks

All v0.6.0 numbers come from [the benchmark results file](benchmarks/final_scorecard.json), with baselines from [`benchmarks/baselines_dev.json`](benchmarks/baselines_dev.json). Timings are warmed wall-clock, shown as GPU / CPU. [`benchmarks/run_benchmarks.py`](benchmarks/run_benchmarks.py) reproduces the synthetic suites.

![Null calibration and hierarchy/scaling benchmarks](figures/fig1_null_and_resolution_limit.png)

*Figures were rendered on v0.4.0/v0.4.1; tables reflect v0.6.0.*

### Null calibration (true K = 1)

| Dataset (N) | **FISSURE v0.6.0** (GPU / CPU) | Leiden (1.0) | Louvain | PhenoGraph | HDBSCAN |
|---|---:|---:|---:|---:|---:|
| Isotropic 50D Gaussian (10k) | **1** (0.58s / 2.65s) | 36 | 33 | 16 | 0 (100% noise) |
| Anisotropic power-law 50D (10k) | **1** (0.50s / 2.20s) | 10 | 8 | 9 | 0 (100% noise) |
| Heavy-tailed Student-t₄ 50D (10k) | **1** (0.48s / 2.27s) | 9 | 9 | 7 | 0 (100% noise) |
| 3D Swiss roll (15k) | **1** (0.64s / 0.64s) | 53 | 52 | 37 | 2 (8% noise) |
| Smooth 10-harmonic trajectory (10k) | **1** (0.68s / 2.40s) | 10 | 10 | 10 | 3 (97% noise) |
| Curved 2D uniform sheet (10k) | **1** (0.55s / 3.67s) | 12 | 10 | 12 | 4 (97% noise) |
| 1M-cell 32D Gaussian (1M) | **1** (9.43s, 4.36 GB) | — | — | — | — |

<details><summary>Multi-seed null and power sweeps</summary>

- 3D Swiss roll 15k: 11/12 (21/24 fresh seeds) K = 1
- Smooth trajectory 10k: 12/12 (24/24 fresh) K = 1
- Area-uniform saddle sheet 10k: 20/20 (38/40 over 40 seeds) K = 1; the legacy parameter-uniform generator, which has a 1.61× Jacobian valley, gives 9/12 / 17/24
- 2D standard Gaussian N = 20k: 39/40 K = 1; 3D: 40/40 K = 1
- 5D Cauchy: 20/20 (N = 2k) and 10/10 (N = 10k) K = 1; anisotropic 50D Student-t₂ N = 10k: 10/10 K = 1
- 2D banana N = 3k: 20/20 K = 1; closed ring N = 2k: 20/20 K = 1 in both 10D and 2D
- 8 extended null families (t₂, t₃, lognormal, exponential, gamma, Poisson, Laplace, scale mixture): 8/8 K = 1
- Bimodal power: 2D 8σ (N = 6k), 3D 8σ (N = 12k), 10D 8σ (N = 10k) and 50D 5σ (N = 10k): 10/10 K = 2 each
- 1,000σ pigeonhole sweep: K = 2 monotonically for 5,000 vs 20..50 and 20,000 vs 24..50 (5,000 vs 16 gives K = 1 at the min_sz = 8 per-fold floor)

</details>

### Resolution limit and multiscale hierarchy

| Benchmark | Metric | **FISSURE v0.6.0** (GPU / CPU) | Leiden (res=1.0) | Leiden (res=0.2) | Louvain | HDBSCAN |
|---|---|---:|---:|---:|---:|---:|
| `rare_extreme_50k` (50k giant + five 0.05%–0.2% rare) | K / ARI / rare F1 / giant intact | K=1, ARI 0.000, rF1 0.002, **100%** (2.70s / 45.32s) | K=11, ARI 0.006, rF1 0.939, 24% | K=6, ARI 0.990, rF1 0.986, 100% | K=13, ARI 0.004 | K=2, ARI -0.001 (71% noise) |
| `multiscale_imbalanced_40k` (200× imbalance, 3 levels) | Leaf / mid / super ARI | **0.997 / 1.000 / 1.000** (K=23, 2.55s / 33.18s) | 1.000 (flat) | 1.000 (flat) | 1.000 (flat) | 1.000 (0% noise) |
| `hierarchical_tree_30k` (3 → 12 → 60 nested) | Leaf / mid / super ARI | **1.000 / 1.000 / 1.000** (K=60, 3.88s / 19.10s) | 1.000 (flat) | 1.000 (flat) | 1.000 (flat) | 1.000 (0% noise) |

On `rare_extreme_50k`, FISSURE keeps the giant whole but merges the five rare populations into it, because they stay connected to it at about 6.8σ. Oracle-tuned Leiden (res=0.2) recovers them (K = 6, ARI 0.990). Mid and super ARI score `model.cut(k)` at the known level counts.

### Real and single-cell data

![Real and single-cell benchmarks and runtime scaling](figures/fig2_benchmarks_and_blind_eval.png)

| Dataset (N, true K) | **FISSURE v0.6.0** (GPU / CPU) | Leiden (res=1.0) | Leiden sweep (0.2–5.0) ARI | Louvain | PhenoGraph | HDBSCAN |
|---|---:|---:|---:|---:|---:|---:|
| MNIST (70,000, 10) | **K=11, ARI 0.913, NMI 0.910** (5.17s / 41.86s) | K=13, ARI 0.850, NMI 0.886 (10.97s) | 0.262–0.905 | ARI 0.785 | — | ARI 0.052 (83% noise) |
| Fashion-MNIST (70,000, 10) | K=10, ARI 0.381, NMI 0.609 (5.04s / 41.70s) | K=23, ARI 0.387, NMI 0.604 (10.31s) | 0.142–0.467 | ARI 0.412 | — | ARI 0.026 (35% noise) |
| Human immune (33,506, 16) | K=23, ARI 0.346, NMI 0.620, rF1 0.203 (2.74s / 14.88s) | K=39, ARI 0.282, NMI 0.639 (5.01s) | 0.168–0.386 | ARI 0.298 | ARI 0.318 (18.5s) | ARI 0.269 (36% noise) |
| Human heart (60,668, 66) | K=30, ARI 0.106, NMI 0.558, rF1 0.212 (6.09s / 36.81s) | K=43, ARI 0.081, NMI 0.563 (8.31s) | 0.039–0.252 | ARI 0.082 | — | ARI 0.577 (28% noise) |
| Hydra atlas (22,707, 38) | K=13, ARI 0.377, NMI 0.687, rF1 0.199 (1.81s / 8.76s) | K=37, ARI 0.611, NMI 0.823 (3.01s) | 0.367–0.617 | ARI 0.621 | ARI 0.611 (13.7s) | ARI 0.134 (52% noise) |
| Human pancreas † (16,382, 14) | K=19, ARI 0.407, NMI 0.655, rF1 0.065 (1.77s / 4.82s) | K=31, ARI 0.296, NMI 0.665 (3.17s) | 0.158–0.411 | ARI 0.316 | ARI 0.314 (9.4s) | ARI 0.111 (43% noise) |
| Human lung † (32,472, 17) | K=25, ARI 0.411, NMI 0.698, rF1 0.026 (2.75s / 13.71s) | K=41, ARI 0.427, NMI 0.734 (4.48s) | 0.224–0.484 | ARI 0.416 | ARI 0.387 (18.1s) | ARI 0.214 (40% noise) |
| PBMC 3k † (2,638, 8) | K=2, ARI 0.355, NMI 0.516, rF1 0.043 (0.23s / 0.32s) | K=8, ARI 0.928, NMI 0.901, rF1 0.929 (0.36s) | 0.141–0.928 | ARI 0.914 | ARI 0.937 (3.3s) | ARI 0.000 (100% noise) |
| Paul15 myeloid † (2,730, 19) | K=2, ARI 0.131, NMI 0.345, rF1 0.018 (0.25s / 0.36s) | K=10, ARI 0.365, NMI 0.577 (0.39s) | 0.169–0.365 | ARI 0.335 | ARI 0.340 (4.3s) | ARI 0.238 (24% noise) |

† Held out during v0.1.0 design and kept as fixed validation sets.

### Megascale and online prediction (H100 GPU)

| Task | Result | Time | Memory |
|---|---|---:|---:|
| 1,000,000 × 32, 20 classes incl. 0.05% rare | K = 20, ARI 1.000, rare F1 1.000 on 7/8 seeds (K = 19, ARI 0.9995 on 1/8); 3/3 runs bit-identical | 9.10 s | 4.36 GB VRAM |
| 10,000,000 × 32, 20 classes incl. 0.05% rare | K = 20, ARI 1.000, rare F1 1.000 (seed 77; 65k Voronoi boundary can merge to K = 19 on unlucky seeds/reductions) | 63.75 s | 4.36 GB VRAM |
| `predict()` on MNIST, 11,211 unseen cells | 403,431 cells/s; test ARI 0.936; OOD AUROC 0.880 | 0.028 s | — |
| `predict()` on Hydra, 4,348 unseen cells | 543,862 cells/s; test ARI 0.353; OOD AUROC 0.894 | 0.008 s | — |

## Limitations

- **Megascale 0.05% boundary.** Above 150k rows, FISSURE coarsens to 65,536 centroids (~33 centroids for a 0.05% population), so recovery at 0.05% is 7/8 seeds across both unequal power-law and nearly-equal 19-group mixtures (merging to K = 19 whenever the 50/50 hash split puts fewer than 10 centroids in one fold).
- **Connected extreme minorities stay merged.** A 50-cell cluster still connected to a large neighbor (e.g. `rare_extreme_50k`, the 15 megakaryocytes in `pbmc3k`) cannot reach significance under the exact binomial test, so FISSURE keeps the parent intact.
- **Smooth continua are under-split.** FISSURE needs a held-out density valley, so differentiation continua stay together (`paul15`: K = 2, ARI 0.131 vs Leiden 0.365).
- **Batch gaps become clusters.** On unintegrated multi-donor data (`human_pancreas`, `human_lung`, `immune_33k`), donor batches are certified as separate clusters. Integrate first.
- **Default Leiden still leads on some data:** Fashion-MNIST ARI, `hydra_22k`, `human_lung`, `pbmc3k` and `paul15`.
- **Determinism is per device and thread count.** CPU/GPU ARI parity is 1.0000 on 17 of 18 benchmarks (0.8937 on `heart_60k`). Deduplicate exact duplicate rows before fitting.

<details><summary>Fixed internal constants</summary>

FISSURE exposes zero dataset-specific clustering tuning knobs. These fixed constants and runtime guardrails live in `src/fissure/`:

| Quantity | Value | Role |
|---|---|---|
| Neighborhood degree k_graph | max(6, min(N − 1, ⌈2 ln N⌉)) | k-NN connectivity, floored at 6 for small N |
| Local shell scale τᵢ² | Median over the inner half of each neighborhood; relative floor 1e-6; edges with exponent > 50.0 dropped | Dimensionless local scale, no phantom edges |
| Canonical row order | Top min(3, D) full-data PCs (exact for D ≤ 128, 12 power steps above) + squared-norm tie-breaker | Permutation-invariant ordering |
| 50/50 split | SplitMix32 bit-mix (0x45D9F3B) over canonical ranks | Deterministic, spatially independent S₁ / S₂ |
| Proposal hierarchy | Paris γ* via nearest-neighbor chain | Reducible, no contraction thresholds |
| Minimum cluster size | max(4, ⌊k_graph / 2⌋) per fold | A cluster must span half a neighborhood ball |
| Family-wise level α | (1 / (ln N)²) / M_cand | Bonferroni budget over all candidate merges |
| Valley search grid | 11 quantiles per side + 19 midpoint ticks, +1 Laplace buffer, ≥ 3 flank counts, tolerance 1e-12 × span | Scale-invariant boundary search on S₁; exact binomial CDF on S₂ |
| Fisher shrinkage λ* | Closed-form Schäfer–Strimmer on ≤ 1024-stride subsample; Woodbury dual when n < D; lam_eff = max(lam, 1e-9) | Covariance shrinkage without O(D³) blowup |
| Principal curve | Fermat cost d² (floor 1e-12 × median τ²), 4 pinned Laplacian passes, ≤ 21 equal-arc-length knots, 2 Hastie–Stuetzle iterations (median tube 0.50), quartile tube q_tube = 0.25 | Single-arc curve for connected pairs |
| Boundary polish and linkage | 3 Markov diffusion steps; height ln(1 + 1/γ*); 1e-300 guard floors; 1e-6 monotonicity step | Smooth boundaries, distinct heights for `cut(k)` |
| Runtime/VRAM scaling | Exact k-NN up to N = 75k (CPU) / 100k (GPU); IVF search above (n_probe 28 CPU, 16 GPU); Voronoi coarsening to 65,536 float64 centroids above N = 150k | Runtime paths, not statistical switches |

</details>

## Citation

See [`CITATION.cff`](CITATION.cff), or use:

```bibtex
@software{tarashansky2026fissure,
  author  = {Tarashansky, Alexander},
  title   = {FISSURE: Zero-Tuning Multiscale Statistical-Flow Clustering},
  version = {0.6.0},
  year    = {2026},
  url     = {https://github.com/openevidence/fissure}
}
```

## License

Released under the [MIT License](LICENSE).
