"""Comprehensive behavioral, invariance, and OOD continuity test suite for FISSURE (CPU & CUDA)."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score, roc_auc_score

from fissure import Fissure, fissure, tl


def _make_multiscale_hierarchy(seed: int = 0):
    """Synthetic 3 super -> 9 mid -> 18 leaf hierarchy in 30D with 6x leaf size imbalance."""
    rng = np.random.default_rng(seed)
    D = 30
    sup_c = rng.standard_normal((3, D)).astype(np.float32) * 14.0
    sizes = [120, 180, 240, 320, 450, 720]
    Xs, y_leaf, y_mid, y_sup = [], [], [], []
    lid, mid = 0, 0
    for s in range(3):
        for _ in range(3):
            mc = sup_c[s] + rng.standard_normal(D).astype(np.float32) * 5.0
            for _ in range(2):
                lc = mc + rng.standard_normal(D).astype(np.float32) * 2.2
                sz = sizes[lid % len(sizes)]
                Xs.append(lc + rng.standard_normal((sz, D)).astype(np.float32) * 0.45)
                y_leaf.append(np.full(sz, lid, dtype=np.int32))
                y_mid.append(np.full(sz, mid, dtype=np.int32))
                y_sup.append(np.full(sz, s, dtype=np.int32))
                lid += 1
            mid += 1
    X = np.vstack(Xs)
    perm = rng.permutation(len(X))
    return (
        X[perm],
        np.concatenate(y_leaf)[perm],
        np.concatenate(y_mid)[perm],
        np.concatenate(y_sup)[perm],
    )


def test_null_calibration_suite_cpu():
    """FISSURE outputs K=1 across unimodal clouds (2D/50D Gaussian, anisotropic, Student-t, Cauchy) and smooth manifolds."""
    rng = np.random.default_rng(101)
    X_iso = rng.standard_normal((2500, 50)).astype(np.float32)
    assert Fissure(device="cpu").fit(X_iso).n_clusters_ == 1

    # 2D standard Gaussian at N=20,000 (verified without any concentric veto!)
    X_2d = np.random.default_rng(7).standard_normal((20000, 2)).astype(np.float32)
    assert Fissure(device="cpu").fit(X_2d).n_clusters_ == 1

    # Heavy-tailed Student-t df=4
    evals = np.arange(1, 51, dtype=np.float32) ** -1.2
    chi2 = rng.chisquare(df=4.0, size=(2500, 1))
    X_t = (rng.standard_normal((2500, 50)) * np.sqrt(evals) / np.sqrt(chi2 / 4.0)).astype(np.float32)
    assert Fissure(device="cpu").fit(X_t).n_clusters_ == 1

    # Heavy-tailed 5D Cauchy df=1 (multi-seed)
    for sd in (101, 102, 103):
        X_cauchy = np.random.default_rng(sd).standard_cauchy((2000, 5)).astype(np.float32)
        assert Fissure(device="cpu").fit(X_cauchy).n_clusters_ == 1

    # 2D banana-shaped Gaussian
    r_b = np.random.default_rng(301)
    xb1 = r_b.standard_normal(3000)
    xb2 = r_b.standard_normal(3000) + 0.5 * (xb1 ** 2 - 1.0)
    assert Fissure(device="cpu").fit(np.column_stack([xb1, xb2]).astype(np.float32)).n_clusters_ == 1

    # Smooth 1D trajectory in 20D
    t = rng.uniform(0.0, 1.0, size=2500)
    X_traj = np.zeros((2500, 20), dtype=np.float32)
    for j in range(5):
        X_traj[:, 2 * j] = (2.0 / (j + 1)) * np.cos((j + 1) * np.pi * t)
        X_traj[:, 2 * j + 1] = (2.0 / (j + 1)) * np.sin((j + 1) * np.pi * t)
    X_traj += rng.standard_normal((2500, 20)).astype(np.float32) * 0.2
    assert Fissure(device="cpu").fit(X_traj).n_clusters_ == 1

    # 3D Swiss Roll
    sr_t = 1.5 * np.pi * (1.0 + 2.0 * rng.uniform(0.0, 1.0, size=4000))
    sr_h = 21.0 * rng.uniform(0.0, 1.0, size=4000)
    X_sr = np.column_stack([sr_t * np.cos(sr_t), sr_h, sr_t * np.sin(sr_t)]).astype(np.float32)
    assert Fissure(device="cpu").fit(X_sr).n_clusters_ == 1


def test_monotone_power_and_low_dim_continuity():
    """Well-separated Gaussians in 2D, 10D, and 50D recover exact K=2 (no D>=3 hole, no stray-bridge collapse)."""
    # 2D separated bimodal Gaussians (verifies deflated Fiedler tol=1e-6 prevents stray-bridge collapse!)
    for sd in (100, 202, 2026):
        r2 = np.random.default_rng(sd)
        X2a = r2.standard_normal((1500, 2)).astype(np.float32)
        X2b = r2.standard_normal((1500, 2)).astype(np.float32)
        X2b[:, 0] += 7.0
        m2 = Fissure(device="cpu").fit(np.vstack([X2a, X2b]))
        assert m2.n_clusters_ == 2
        assert adjusted_rand_score([0] * 1500 + [1] * 1500, m2.labels_) > 0.98

    # Wide-matrix (n << D) Woodbury Fisher check: 150 x 5000 must run fast without O(D^3) blowup
    rw = np.random.default_rng(77)
    Xw = rw.standard_normal((150, 5000)).astype(np.float32)
    assert Fissure(device="cpu").fit(Xw).n_clusters_ == 1

    # Bridged 10D Gaussians (20% uniform bridge across d=12) must remain separated (Issue #1 regression)
    r_br = np.random.default_rng(12120)
    X_br = np.vstack([
        r_br.standard_normal((1600, 10)),
        r_br.standard_normal((1600, 10)) + np.eye(1, 10)[0] * 12.0,
        np.column_stack([r_br.uniform(0.0, 12.0, 800), r_br.standard_normal((800, 9))]),
    ]).astype(np.float32)
    assert Fissure(device="cpu").fit(X_br).n_clusters_ >= 2

    # 10D 8-sigma bimodal
    for sd in (401, 402):
        r = np.random.default_rng(sd)
        Xa = r.standard_normal((2000, 10)).astype(np.float32)
        Xb = r.standard_normal((2000, 10)).astype(np.float32)
        Xb[:, 0] += 8.0
        m = Fissure(device="cpu").fit(np.vstack([Xa, Xb]))
        assert m.n_clusters_ == 2
        assert adjusted_rand_score([0] * 2000 + [1] * 2000, m.labels_) > 0.99

    # 50D 5-sigma bimodal (direct Boruvka hierarchy)
    r5 = np.random.default_rng(501)
    Xa = r5.standard_normal((2500, 50)).astype(np.float32)
    Xb = r5.standard_normal((2500, 50)).astype(np.float32)
    Xb[:, 0] += 5.0
    m5 = Fissure(device="cpu").fit(np.vstack([Xa, Xb]))
    assert m5.n_clusters_ == 2
    assert adjusted_rand_score([0] * 2500 + [1] * 2500, m5.labels_) > 0.95


def test_resolution_limit_imbalanced_recovery():
    """FISSURE keeps a large homogeneous giant 100% intact while resolving clean minority populations."""
    rng = np.random.default_rng(7)
    D = 25
    X_giant = rng.standard_normal((4000, D)).astype(np.float32)
    X_rare1 = rng.standard_normal((80, D)).astype(np.float32) * 0.7
    X_rare1[:, 0] += 7.5
    X_rare2 = rng.standard_normal((120, D)).astype(np.float32) * 0.7
    X_rare2[:, 1] += 7.5
    X = np.vstack([X_giant, X_rare1, X_rare2])
    y = np.array([0] * 4000 + [1] * 80 + [2] * 120, dtype=np.int32)
    perm = rng.permutation(len(y))
    m = Fissure(device="cpu").fit(X[perm])
    assert m.n_clusters_ == 3
    assert adjusted_rand_score(y[perm], m.labels_) > 0.99


def test_multiscale_hierarchy_consistency_and_exact_cut_counts():
    """FISSURE recovers exact 3-level hierarchy AND cut(k) returns exactly k clusters for every k."""
    X, y_leaf, y_mid, y_sup = _make_multiscale_hierarchy(seed=42)
    model = Fissure(device="cpu").fit(X)
    assert model.n_clusters_ == 18
    assert adjusted_rand_score(y_leaf, model.labels_) > 0.99
    assert adjusted_rand_score(y_mid, model.cut(9)) > 0.99
    assert adjusted_rand_score(y_sup, model.cut(3)) > 0.99
    for k in (1, 2, 3, 5, 7, 9, 12, 18):
        assert len(np.unique(model.cut(k))) == k


def test_exact_determinism_row_perm_shift_and_scale_invariance():
    """FISSURE is bit-for-bit deterministic across repeated runs, row permutations, +1e5 shifts, and 1e-12 scaling."""
    rng = np.random.default_rng(19)
    u = rng.uniform(-1.0, 1.0, size=2000)
    v = rng.uniform(-1.0, 1.0, size=2000)
    X_sheet = np.column_stack([3.0 * u, 3.0 * v, 0.5 * np.sin(np.pi * u)]).astype(np.float32)
    l_s1 = Fissure(device="cpu").fit_predict(X_sheet)
    l_s2 = Fissure(device="cpu").fit_predict(X_sheet)
    assert np.array_equal(l_s1, l_s2)

    X, _, _, _ = _make_multiscale_hierarchy(seed=11)
    l1 = fissure(X, device="cpu")
    l2 = fissure(X, device="cpu")
    assert np.array_equal(l1, l2)

    perm = rng.permutation(len(X))
    l_perm = fissure(X[perm], device="cpu")
    assert adjusted_rand_score(l1[perm], l_perm) == 1.0

    l_shift = fissure((X.astype(np.float64) + 1e5).astype(np.float64), device="cpu")
    assert adjusted_rand_score(l1, l_shift) == 1.0

    l_small = fissure((X.astype(np.float64) * 1e-12).astype(np.float64), device="cpu")
    assert adjusted_rand_score(l1, l_small) == 1.0


def test_online_predict_coarse_id_alignment_and_ood_novelty():
    """Online predict() preserves reference labels, matches cut(k) IDs on single-cluster queries, and flags OOD."""
    X, y_leaf, _, y_sup = _make_multiscale_hierarchy(seed=99)
    in_mask = y_sup != 2
    X_in, y_in = X[in_mask], y_leaf[in_mask]
    X_ood = X[~in_mask]

    n_tr = int(0.8 * len(X_in))
    X_tr, X_te = X_in[:n_tr], X_in[n_tr:]
    y_te = y_in[n_tr:]

    model = Fissure(device="cpu").fit(X_tr)
    ref_snap = model.labels_.copy()
    probs, nov_in = model.predict_proba(X_te)
    _, nov_ood = model.predict_proba(X_ood)
    assert np.array_equal(model.labels_, ref_snap)
    assert adjusted_rand_score(y_te, np.argmax(probs, axis=1)) > 0.99

    auroc = roc_auc_score(
        np.concatenate([np.zeros(len(nov_in)), np.ones(len(nov_ood))]),
        np.concatenate([nov_in, nov_ood]),
    )
    assert auroc > 0.95

    coarse_ref = model.cut(2)
    for target_cid in (0, 1):
        sub_idx = np.where(coarse_ref == target_cid)[0][:25]
        pred_sub = model.predict(X_tr[sub_idx], n_clusters=2)
        assert float(np.mean(pred_sub == target_cid)) > 0.95


def test_anndata_wrapper_and_h5ad_roundtrip(tmp_path):
    """fissure.tl.fissure(adata) writes HDF5-safe arrays that survive write_h5ad -> read_h5ad -> tl.predict."""
    ad = pytest.importorskip("anndata")
    X, y_leaf, _, _ = _make_multiscale_hierarchy(seed=5)
    adata_ref = ad.AnnData(X=X[:2000])
    adata_q = ad.AnnData(X=X[2000:])
    tl.fissure(adata_ref, device="cpu")
    assert "fissure" in adata_ref.obs
    assert "fissure" in adata_ref.uns

    h5_path = tmp_path / "fissure_roundtrip.h5ad"
    adata_ref.write_h5ad(h5_path)
    adata_loaded = ad.read_h5ad(h5_path)

    tl.predict(adata_q, adata_loaded, device="cpu")
    assert "fissure" in adata_q.obs
    assert "fissure_novelty" in adata_q.obs
    assert adjusted_rand_score(y_leaf[2000:], adata_q.obs["fissure"].astype(int).to_numpy()) > 0.99


def test_edge_cases_ood_continuity_and_cuda_parity():
    """Handles N=1, N=2, N=15/16 continuity, NaN validation, and CPU/CUDA parity cleanly."""
    m1 = Fissure(device="cpu").fit(np.ones((1, 5), dtype=np.float32))
    assert m1.n_clusters_ == 1 and m1.labels_.tolist() == [0]

    m2 = Fissure(device="cpu").fit(np.array([[0.0, 1.0], [1.0, 2.0]], dtype=np.float32))
    assert m2.n_clusters_ == 1
    p2, nov2 = m2.predict_proba(np.array([[0.5, 1.5]], dtype=np.float32))
    assert np.all(np.isfinite(p2)) and np.all(np.isfinite(nov2))

    # Continuity across old N=15 vs N=16 boundary (both behave identically on small Gaussian!)
    rng = np.random.default_rng(77)
    X16 = rng.standard_normal((16, 4)).astype(np.float32)
    assert Fissure(device="cpu").fit(X16[:15]).n_clusters_ == 1
    assert Fissure(device="cpu").fit(X16).n_clusters_ == 1

    with pytest.raises(ValueError, match="NaN"):
        m2.predict_proba(np.array([[np.nan, 0.0]], dtype=np.float32))

    try:
        import torch
    except ImportError:
        return
    if not torch.cuda.is_available():
        return
    X, _, _, _ = _make_multiscale_hierarchy(seed=3)
    l_cpu = fissure(X, device="cpu")
    l_gpu = fissure(X, device="cuda")
    assert adjusted_rand_score(l_cpu, l_gpu) > 0.999


def test_dense_fisher_singular_shrinkage_guard():
    """Dense Fisher solve guards zero Ledoit-Wolf shrinkage on perfectly correlated features like Woodbury."""
    x = np.repeat([0.0, 2.0, 10.0, 12.0], [5, 4, 7, 8]).astype(np.float32)
    X = np.column_stack([x, x])
    model = Fissure(device="cpu").fit(X)
    assert model.n_clusters_ == 2
    assert np.all(np.isfinite(model.labels_))


def test_predict_rejects_sliced_anndata_reference():
    """Reconstructing a non-megascale predictor from a sliced AnnData raises instead of misaligning labels."""
    ad = pytest.importorskip("anndata")
    from fissure import tl

    rng = np.random.default_rng(0)
    X = rng.standard_normal((200, 2)).astype(np.float32)
    X[100:, 0] += 10.0
    adata = ad.AnnData(X)
    tl.fissure(adata, device="cpu")

    # Full fitted reference transfers cluster 1 onto cluster-1 query cells accurately.
    q_full = tl.predict(adata[100:].copy(), adata, device="cpu", copy=True)
    assert set(q_full.obs["fissure"].astype(str)) == {"1"}

    # Sliced reference retains uns["fissure"] from 200 cells while X has 100 rows; must fail loudly.
    with pytest.raises(ValueError, match="does not match fitted Fissure metadata"):
        tl.predict(adata[100:].copy(), adata[100:], device="cpu", copy=True)


def test_pigeonhole_bridge_1000sigma_monotonicity():
    """Dropping expon > 50 phantom edges prevents well-separated small clusters (<= k_g) from collapsing."""
    for na, nbs in ((5000, (20, 24, 30, 44)), (20000, (24, 30, 36, 44))):
        for nb in nbs:
            rng = np.random.default_rng(7)
            Xa = rng.standard_normal((na, 10)).astype(np.float32)
            Xb = rng.standard_normal((nb, 10)).astype(np.float32)
            Xb[:, 0] += 1000.0
            m = Fissure(device="cpu").fit(np.vstack([Xa, Xb]))
            assert m.n_clusters_ == 2, f"Expected K=2 for {na} vs {nb} at 1000sigma, got {m.n_clusters_}"


def test_closed_loop_ring_null_calibration():
    """Fermat-geodesic principal curve follows a single arc on closed loops (Ring S^1) instead of folding."""
    for sd in (500, 501, 502, 503, 504):
        rng = np.random.default_rng(sd)
        th = rng.uniform(0.0, 2.0 * np.pi, size=2000)
        X = np.zeros((2000, 10), dtype=np.float32)
        X[:, 0] = 5.0 * np.cos(th)
        X[:, 1] = 5.0 * np.sin(th)
        X += rng.standard_normal((2000, 10)).astype(np.float32) * 0.25
        assert Fissure(device="cpu").fit(X).n_clusters_ == 1


def test_area_uniform_saddle_sheet_null_calibration():
    """Exact Riemannian area-uniform (sqrt(det g) rejection-sampled) curved saddle sheet yields K=1."""
    max_jac = float(np.sqrt(9.0 * (9.0 + (1.2 * np.pi) ** 2 + (0.6 * np.pi) ** 2)))
    for sd in (100, 101, 102):
        rng = np.random.default_rng(sd)
        us, vs, tot = [], [], 0
        while tot < 4000:
            uc = rng.uniform(-1.0, 1.0, size=8192)
            vc = rng.uniform(-1.0, 1.0, size=8192)
            zu = 1.2 * np.pi * np.cos(np.pi * uc) * np.cos(0.5 * np.pi * vc)
            zv = -0.6 * np.pi * np.sin(np.pi * uc) * np.sin(0.5 * np.pi * vc)
            acc = rng.uniform(0.0, max_jac, size=8192) < np.sqrt(9.0 * (9.0 + zu * zu + zv * zv))
            us.append(uc[acc])
            vs.append(vc[acc])
            tot += int(acc.sum())
        u, v = np.concatenate(us)[:4000], np.concatenate(vs)[:4000]
        X = np.zeros((4000, 50), dtype=np.float32)
        X[:, 0], X[:, 1] = 3.0 * u, 3.0 * v
        X[:, 2] = 1.2 * np.sin(np.pi * u) * np.cos(0.5 * np.pi * v)
        X += rng.standard_normal((4000, 50)).astype(np.float32) * 0.2
        assert Fissure(device="cpu").fit(X).n_clusters_ == 1


def test_duplicate_and_integer_lattice_rows_terminate():
    """FISSURE terminates cleanly on rounded integer-lattice inputs and duplicated-row scale-gap inputs."""
    rng = np.random.default_rng(0)
    U = np.vstack([
        rng.normal(0.0, 3.0, (6000, 2)),
        rng.normal(0.0, 3.0, (6000, 2)) + np.array([18.0, 0.0]),
    ])
    m_lat = Fissure(device="cpu").fit(np.round(U).astype(np.float32))
    assert m_lat.n_clusters_ >= 1 and len(m_lat.labels_) == 12000

    # Duplicated rows with tight-cluster scale gap (2x repeated)
    X_tight = rng.normal(0.0, 0.01, (2000, 5)) + np.array([0.0, 30.0, 0.0, 0.0, 0.0])
    X_b1 = rng.normal(0.0, 1.0, (1000, 5))
    X_b2 = rng.normal(0.0, 1.0, (1000, 5)) + np.array([5.0, 0.0, 0.0, 0.0, 0.0])
    X_dup = np.repeat(np.vstack([X_tight, X_b1, X_b2]), 2, axis=0).astype(np.float32)
    m_dup = Fissure(device="cpu").fit(X_dup)
    assert m_dup.n_clusters_ >= 2 and len(m_dup.labels_) == len(X_dup)


def test_smooth_density_gradient_trajectories_stay_whole():
    """S1 regression: smooth 1D trajectories with non-uniform density gradients remain K=1."""
    for kind in ("uniform", "exp", "halfnormal", "beta_2_5"):
        for d in (10, 50):
            r = np.random.default_rng([1, 2000, d, len(kind)])
            if kind == "exp":
                t = r.exponential(3.0, 2000)
            elif kind == "halfnormal":
                t = np.abs(r.standard_normal(2000)) * 4.0
            elif kind == "uniform":
                t = r.uniform(0.0, 10.0, 2000)
            else:
                t = r.beta(2.0, 5.0, 2000) * 10.0
            X = 0.2 * r.standard_normal((2000, d))
            X[:, 0] += t
            X[:, 1] += np.sin(t)
            assert Fissure(device="cpu").fit(X.astype(np.float32)).n_clusters_ == 1, f"Split on {kind} d={d}"


def test_skewed_and_heavy_tailed_independent_axes_stay_whole():
    """S2 regression: Gamma(0.5) 10k x 30 & LogNormal(1.0) 10k x 30 stay K=1 (failed K=30 without retention weighting)."""
    rng = np.random.default_rng(2026)
    for name, X in [
        ("gamma_05_10k_d30", rng.gamma(0.5, size=(10000, 30))),
        ("lognormal_10_10k_d30", np.exp(rng.standard_normal((10000, 30)))),
        ("gamma_1_10k_d32", rng.gamma(1.0, size=(10000, 32))),
    ]:
        assert Fissure(device="cpu").fit(X.astype(np.float32)).n_clusters_ == 1, f"Split on {name}"


def _assert_refines(fine: np.ndarray, coarse: np.ndarray) -> None:
    """Assert every cluster in ``fine`` lies inside a single cluster in ``coarse``."""
    k_f = int(fine.max()) + 1
    first = np.full(k_f, -1, dtype=np.int64)
    for f_id, c_id in zip(fine.tolist(), coarse.tolist()):
        if first[f_id] == -1:
            first[f_id] = c_id
        else:
            assert first[f_id] == c_id


def test_fine_hierarchy_margin_order_monotonicity_and_ties():
    """Sub-canonical unwinding picks smallest exposed margin, respects parent order, and breaks ties canonically."""
    from fissure._core import _collapse, _fine_hierarchy

    # 5 candidate leaves with distinct 1D centers at 0, 1, 2, 3, 4 (given in scrambled raw order).
    sites = np.array([[0.0], [1.0], [2.0], [3.0], [4.0]], dtype=np.float64)
    count = np.ones(5, dtype=np.int64)
    # Canonical centers: raw 3->0, raw 1->1, raw 4->2, raw 0->3, raw 2->4.
    z_cand = np.array([3, 1, 4, 0, 2], dtype=np.int32)
    # Root A merges {0,1} (raw 3,1) at margin 0.2, then merges with {2} (raw 4) at margin 4.0 (node 6).
    # Root B merges {3,4} (raw 0,2) at margin 1.0 (node 7).
    # Exposed roots are node 6 (margin 4.0) and node 7 (margin 1.0): even though node 5 inside A has
    # margin 0.2, node 7 MUST split first (K=2->3), then node 6 (K=3->4), then node 5 (K=4->5).
    merges = [(3, 1, 0.2), (5, 4, 4.0), (0, 2, 1.0)]
    cand_ref, joins = _fine_hierarchy(z_cand, merges, sites, count)
    np.testing.assert_array_equal(cand_ref, np.arange(5, dtype=np.int32))
    assert joins.shape == (3, 2) and joins.dtype == np.int32
    for t in range(len(joins)):
        assert 0 <= joins[t, 0] < joins[t, 1] < 5 + t

    # k=3 splits {3,4}, leaving {0,1,2} intact.
    c3 = _collapse(5, joins[:2])
    assert c3[0] == c3[1] == c3[2] and c3[3] != c3[4] and len(set(c3)) == 3
    # k=4 splits {0,1,2} into {0,1} and {2}.
    c4 = _collapse(5, joins[:1])
    assert c4[0] == c4[1] and len(set(c4)) == 4
    # k=5 leaves all 5 singletons.
    c5 = _collapse(5, joins[:0])
    assert len(set(c5)) == 5

    # Exact tie (0.0 and +inf) and swapped child order produce identical canonical join table.
    merges_tie_a = [(3, 1, 0.0), (0, 2, 0.0)]
    merges_tie_b = [(2, 0, 0.0), (1, 3, 0.0)]
    _, ja = _fine_hierarchy(z_cand, merges_tie_a, sites, count)
    _, jb = _fine_hierarchy(z_cand, merges_tie_b, sites, count)
    np.testing.assert_array_equal(ja, jb)
    # {0,1} has smaller canonical min_leaf than {3,4}, so {0,1} unwinds first (applied last in joins).
    ct = _collapse(5, ja[:1])
    assert ct[0] != ct[1] and ct[3] == ct[4]

    _, j_inf = _fine_hierarchy(z_cand, [(3, 1, float("inf")), (0, 2, 0.5)], sites, count)
    ci = _collapse(5, j_inf[:1])
    assert ci[0] == ci[1] and ci[3] != ci[4]


def test_finer_than_canonical_cut_nesting_invariance_and_predict(tmp_path):
    """cut(k) and predict(X, n_clusters=k) slice the full candidate tree cleanly and survive h5ad round-trip."""
    ad = pytest.importorskip("anndata")
    rng = np.random.default_rng(17)
    # Two separated clouds, one broad so coarsening merges >1 proposal leaves while keeping K_canon=2.
    X = np.vstack([
        rng.standard_normal((1200, 3)),
        rng.standard_normal((300, 3)) + np.array([12.0, 0.0, 0.0]),
    ]).astype(np.float32)
    m = Fissure(device="cpu").fit(X)
    kc = m.n_clusters_
    nc = m.stats_["n_candidates"]
    assert kc == 2 and nc > kc, f"Expected kc=2 < nc, got kc={kc}, nc={nc}"
    assert m.linkage_.shape == (kc - 1, 4)

    # Validation errors on invalid k and unfitted instance.
    with pytest.raises(RuntimeError):
        Fissure().cut(1)
    with pytest.raises(RuntimeError):
        Fissure().predict(X[:5], n_clusters=2)
    for bad in (0, -3):
        with pytest.raises(ValueError, match=">= 1"):
            m.cut(bad)
        with pytest.raises(ValueError, match=">= 1"):
            m.predict(X[:5], n_clusters=bad)
    with pytest.raises(TypeError):
        m.cut(2.5)

    # Exact counts, contiguous IDs, strict nesting, and immutability across 1 .. nc + 5.
    canon_snap = m.labels_.copy()
    prev = None
    cuts = {}
    for k in range(1, nc + 6):
        ck = m.cut(k)
        assert ck.dtype == np.int32 and ck.shape == (len(X),)
        expected_k = min(k, nc)
        uniq = np.unique(ck)
        np.testing.assert_array_equal(uniq, np.arange(expected_k, dtype=np.int32))
        if prev is not None:
            _assert_refines(ck, prev)
        if k > kc:
            _assert_refines(ck, canon_snap)
        prev = ck
        cuts[k] = ck.copy()
    np.testing.assert_array_equal(cuts[kc], canon_snap)
    np.testing.assert_array_equal(cuts[nc], cuts[nc + 5])
    # Mutating a returned cut never mutates stored state.
    tmp = m.cut(kc + 1)
    tmp[:] = -99
    np.testing.assert_array_equal(m.cut(kc + 1), cuts[kc + 1])
    np.testing.assert_array_equal(m.labels_, canon_snap)

    # Exact row-permutation invariance for all k in 1 .. nc + 2.
    perm = rng.permutation(len(X))
    mp = Fissure(device="cpu").fit(X[perm])
    assert mp.stats_["n_candidates"] == nc
    for k in range(1, nc + 3):
        np.testing.assert_array_equal(mp.cut(k), cuts[k][perm])

    # Exact CPU/CUDA parity for all k when CUDA is available.
    try:
        import torch
        if torch.cuda.is_available():
            mg = Fissure(device="cuda").fit(X)
            for k in range(1, nc + 3):
                np.testing.assert_array_equal(mg.cut(k), cuts[k])
    except ImportError:
        pass

    # predict(X, n_clusters=k) matches cut(k) IDs on exact non-megascale reference points; empty query works.
    probs, _ = m.predict_proba(X[:10])
    assert probs.shape == (10, kc)
    for k in (1, kc, kc + 1, nc, nc + 3):
        np.testing.assert_array_equal(m.predict(X, n_clusters=k), cuts[k])
        assert m.predict(X[:0], n_clusters=k).shape == (0,)

    # AnnData h5ad round-trip preserves fine-cut prediction; legacy h5ad without fine tree clamps at kc.
    adata_ref = ad.AnnData(X=X)
    adata_q = ad.AnnData(X=X[:200])
    tl.fissure(adata_ref, device="cpu")
    assert "candidate_labels_ref" in adata_ref.uns["fissure"]
    assert "candidate_joins" in adata_ref.uns["fissure"]
    h5_path = tmp_path / "fine_tree.h5ad"
    adata_ref.write_h5ad(h5_path)
    loaded = ad.read_h5ad(h5_path)
    for k in (1, kc, kc + 1, nc, nc + 4):
        out = tl.predict(adata_q, loaded, n_clusters=k, device="cpu", copy=True)
        np.testing.assert_array_equal(out.obs["fissure"].astype(int).to_numpy(), cuts[k][:200])
        assert list(out.obs["fissure"].cat.categories) == [str(i) for i in range(min(k, nc))]
        conf = out.obs["fissure_confidence"].to_numpy()
        assert np.all(np.isfinite(conf)) and np.all((conf >= 0.0) & (conf <= 1.0))

    del loaded.uns["fissure"]["candidate_labels_ref"]
    del loaded.uns["fissure"]["candidate_joins"]
    legacy_path = tmp_path / "legacy_tree.h5ad"
    loaded.write_h5ad(legacy_path)
    legacy = ad.read_h5ad(legacy_path)
    out_legacy = tl.predict(adata_q, legacy, n_clusters=nc + 2, device="cpu", copy=True)
    np.testing.assert_array_equal(out_legacy.obs["fissure"].astype(int).to_numpy(), cuts[kc][:200])
    assert list(out_legacy.obs["fissure"].cat.categories) == [str(i) for i in range(kc)]

    # K_canon == 1 with n_candidates > 1 exposes 2..nc fine cuts cleanly.
    X_null = rng.standard_normal((1200, 3)).astype(np.float32)
    mn = Fissure(device="cpu").fit(X_null)
    assert mn.n_clusters_ == 1 and mn.stats_["n_candidates"] > 1
    assert np.array_equal(mn.cut(1), np.zeros(len(X_null), dtype=np.int32))
    assert len(np.unique(mn.cut(2))) == 2
    assert len(np.unique(mn.cut(mn.stats_["n_candidates"]))) == mn.stats_["n_candidates"]

    # Refitting an existing instance from M > K to N=1 clears sub-canonical state and clamps at 1.
    m.fit(np.ones((1, 4), dtype=np.float32))
    assert m.n_clusters_ == 1 and m.stats_["n_candidates"] == 1
    assert m._candidate_labels is None and m._candidate_joins is None
    np.testing.assert_array_equal(m.cut(1), np.array([0], dtype=np.int32))
    np.testing.assert_array_equal(m.cut(5), np.array([0], dtype=np.int32))
    np.testing.assert_array_equal(m.predict(np.zeros((3, 4), dtype=np.float32), n_clusters=5), np.zeros(3, dtype=np.int32))

    # M == K omits optional candidate arrays from AnnData metadata.
    ad_one = ad.AnnData(X=np.ones((1, 4), dtype=np.float32))
    tl.fissure(ad_one, device="cpu")
    assert "candidate_labels_ref" not in ad_one.uns["fissure"]
    assert "candidate_joins" not in ad_one.uns["fissure"]


def test_finer_than_canonical_cut_packed_quadrature_bounded(monkeypatch, tmp_path):
    """Above site capacity, fine candidate arrays stay bounded at site count and save cleanly."""
    ad = pytest.importorskip("anndata")
    from fissure import _support as support

    monkeypatch.setattr(support, "CAPACITY", 64)
    rng = np.random.default_rng(31)
    X = np.vstack([
        rng.standard_normal((180, 2)),
        rng.standard_normal((60, 2)) + np.array([15.0, 0.0]),
    ]).astype(np.float32)
    m = Fissure(device="cpu").fit(X)
    kc = m.n_clusters_
    nc = m.stats_["n_candidates"]
    assert m.stats_["n_graph_sites"] == 64 and m._is_megascale
    assert nc > kc
    assert m._candidate_labels.dtype == np.uint8 and len(m._candidate_labels) == len(X)
    assert len(m._candidate_labels_ref) == 64
    for k in range(1, nc + 2):
        ck = m.cut(k)
        assert len(np.unique(ck)) == min(k, nc)
        if k > kc:
            _assert_refines(ck, m.labels_)
    adata = ad.AnnData(X=X)
    tl.fissure(adata, device="cpu")
    assert len(adata.uns["fissure"]["candidate_labels_ref"]) == 64
    path = tmp_path / "packed_fine.h5ad"
    adata.write_h5ad(path)
    loaded = ad.read_h5ad(path)
    out = tl.predict(ad.AnnData(X=X[:50]), loaded, n_clusters=nc, device="cpu", copy=True)
    assert list(out.obs["fissure"].cat.categories) == [str(i) for i in range(nc)]


def test_v080_disconnected_components_context_invariance(tmp_path):
    """Verify disconnected components factor exactly (fails if component factorization is reverted)."""
    import anndata as ad
    from scipy.cluster.hierarchy import is_valid_linkage
    from fissure import tl

    rng = np.random.default_rng(101)
    Xa = np.vstack([rng.standard_normal((200, 20)) * 0.6 + np.eye(1, 20, i)[0] * 3.8 for i in range(4)]).astype(np.float32)
    Xb = np.vstack([rng.standard_normal((140, 20)) * 0.75 + np.eye(1, 20, i + 4)[0] * 3.4 for i in range(3)]).astype(np.float32)
    Xb[:, 0] += 250.0
    Xab = np.vstack([Xa, Xb])

    ma = Fissure(device="cpu").fit(Xa)
    mb = Fissure(device="cpu").fit(Xb)
    mab = Fissure(device="cpu").fit(Xab)
    assert ma.n_clusters_ == 4 and mb.n_clusters_ == 3
    assert mab.stats_.get("n_components", 1) >= 2
    assert mab.n_clusters_ == ma.n_clusters_ + mb.n_clusters_
    assert adjusted_rand_score(ma.labels_, mab.labels_[:len(Xa)]) == 1.0
    assert adjusted_rand_score(mb.labels_, mab.labels_[len(Xa):]) == 1.0
    assert is_valid_linkage(mab.linkage_)

    perm = rng.permutation(len(Xab))
    mp = Fissure(device="cpu").fit(Xab[perm])
    inv = np.argsort(perm)
    assert np.array_equal(mab.labels_, mp.labels_[inv])
    assert np.array_equal(mab.linkage_, mp.linkage_)
    for k in range(1, mab.stats_["n_candidates"] + 1):
        assert np.array_equal(mab.cut(k), mp.cut(k)[inv])

    adata = ad.AnnData(X=np.zeros((len(Xab), 4), dtype=np.float32), obsm={"X_pca": Xab})
    tl.fissure(adata, device="cpu")
    p = tmp_path / "cc_ref.h5ad"
    adata.write_h5ad(p)
    re = ad.read_h5ad(p)
    q = ad.AnnData(X=np.zeros((20, 4), dtype=np.float32), obsm={"X_pca": Xab[:20]})
    tl.predict(q, re)
    assert np.array_equal(q.obs["fissure"].astype(int).to_numpy(), mab.labels_[:20])


def test_v080_pure_dc_bypass_skewed_200k_and_wishart_small_n():
    """Mutant-proof guards for BOTH pure DC Schur bypass AND 1-stage Wishart contraction."""
    rng = np.random.default_rng(206100)
    X_skew = rng.gamma(0.5, 1.0, size=(200000, 50)).astype(np.float32)
    assert Fissure(device="cpu").fit(X_skew).n_clusters_ == 1

    from fissure import _stats, _support, _graph, _propose
    r_w = np.random.default_rng(2026)
    X_sn = np.vstack([
        r_w.standard_normal((75, 50)) * 0.75 + np.eye(1, 50, i)[0] * 3.2
        for i in range(3)
    ]).astype(np.float32)
    xr = _support.Rows(X_sn)
    sites, owner, count = _support.quadrature(xr, "cpu")
    ev = xr.span()
    w, _, _, _, _ = _graph.graph(sites, count, "cpu", len(ev))
    z0 = _propose.propose(w)
    q0 = _propose.contract(w, z0)
    v0 = np.asarray(q0.sum(axis=1)).ravel()
    parts = [None] * len(v0)
    for bi, blk in _stats._blocks(xr, z0, owner):
        mu = blk.mean(axis=0); dl = blk - mu
        pt = _stats._Moments(len(blk), mu, dl.T @ dl)
        parts[bi] = pt if parts[bi] is None else parts[bi].join(pt)
    within = sum(pt.scatter for pt in parts)
    within.flat[:: 51] += 1e-3
    dim_arr, _, _ = _stats._radial_noise(xr, z0, owner, parts, within, q0, v0)
    assert isinstance(dim_arr, np.ndarray) and dim_arr.ndim == 1
    assert float(dim_arr.max()) < 50.0 * 0.85


def test_v080_empty_zero_column_latent_and_tl_integer_depth(tmp_path):
    """Verify (N, 0) empty latent handling and strict integer-count check in tl.fissure."""
    import warnings
    import anndata as ad
    from scipy import sparse
    from fissure import tl

    for X0, Xq in [
        (np.empty((80, 0), dtype=np.float32), np.empty((16, 0), dtype=np.float32)),
        (sparse.csr_matrix((80, 0), dtype=np.float32), sparse.csr_matrix((16, 0), dtype=np.float32)),
    ]:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            m = Fissure(device="cpu").fit(X0)
        assert any(issubclass(w.category, UserWarning) and "0 features" in str(w.message) for w in caught)
        assert m.n_clusters_ == 1 and np.all(m.labels_ == 0) and m.linkage_.shape == (0, 4)
        assert np.all(m.cut(4) == 0)
        probs, nov = m.predict_proba(Xq)
        assert probs.shape == (16, 1) and np.allclose(probs, 1.0) and np.allclose(nov, 0.0)
        assert np.all(m.predict(Xq) == 0)

    rng = np.random.default_rng(7)
    X_pca = np.vstack([rng.standard_normal((100, 10)), rng.standard_normal((100, 10)) + 8.0]).astype(np.float32)
    float_counts = np.log1p(rng.exponential(5.0, size=(200, 20))).astype(np.float32)
    ad_float = ad.AnnData(X=float_counts, layers={"counts": float_counts}, obsm={"X_pca": X_pca})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tl.fissure(ad_float, device="cpu")
    assert any(issubclass(w.category, UserWarning) and "non-integer" in str(w.message) for w in caught)
    assert ad_float.uns["fissure"]["depth_association"]["source"] == "none"

    int_counts = rng.poisson(3.0, size=(200, 20)).astype(np.float32)
    int_counts[100:] *= 4.0
    ad_int = ad.AnnData(X=float_counts, layers={"counts": sparse.csr_matrix(int_counts)}, obsm={"X_pca": X_pca})
    tl.fissure(ad_int, device="cpu")
    da = ad_int.uns["fissure"]["depth_association"]
    assert da["source"] == "layers['counts']"
    assert len(da["split_spearman_r"]) == 1 and da["split_spearman_r"][0] > 0.7
    p_h5 = tmp_path / "depth_int.h5ad"
    ad_int.write_h5ad(p_h5)
    re = ad.read_h5ad(p_h5)
    assert re.uns["fissure"]["depth_association"]["source"] == "layers['counts']"


def test_v080_orientation_sign_and_orthogonal_rotation_invariance():
    """Verify exact ARI=1.000000 under -X, random column-sign flips, and 30D orthogonal QR rotations."""
    rng = np.random.default_rng(77)
    X = np.vstack([
        rng.standard_normal((160, 30)) * 0.5 + np.eye(1, 30, i)[0] * 4.5
        for i in range(4)
    ]).astype(np.float32)
    m0 = Fissure(device="cpu").fit(X)
    assert m0.n_clusters_ == 4

    # Negation -X
    mn = Fissure(device="cpu").fit(-X)
    assert mn.n_clusters_ == m0.n_clusters_ and adjusted_rand_score(m0.labels_, mn.labels_) == 1.0

    # Random column-sign flips
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=X.shape[1])
    ms = Fissure(device="cpu").fit(X * signs)
    assert ms.n_clusters_ == m0.n_clusters_ and adjusted_rand_score(m0.labels_, ms.labels_) == 1.0

    # Random 30D orthogonal rotation X @ Q
    Q, _ = np.linalg.qr(rng.standard_normal((30, 30)))
    mr = Fissure(device="cpu").fit((X.astype(np.float64) @ Q).astype(np.float32))
    assert mr.n_clusters_ == m0.n_clusters_ and adjusted_rand_score(m0.labels_, mr.labels_) == 1.0


def test_v080_tl_backed_sparse_and_large_float_non_integer(tmp_path):
    """Verify tl.fissure works on backed='r' sparse AnnData and rejects large non-integer floats."""
    import warnings
    import anndata as ad
    from scipy import sparse
    from fissure import tl

    rng = np.random.default_rng(19)
    X_pca = np.vstack([rng.standard_normal((80, 8)), rng.standard_normal((80, 8)) + 7.0]).astype(np.float32)
    X_sp = sparse.random(160, 50, density=0.1, format="csr", random_state=rng, dtype=np.float32)
    p_backed = tmp_path / "backed_sparse.h5ad"
    ad.AnnData(X=X_sp, obsm={"X_pca": X_pca}).write_h5ad(p_backed)
    ad_b = ad.read_h5ad(p_backed, backed="r")
    try:
        tl.fissure(ad_b, device="cpu")
        assert ad_b.uns["fissure"]["n_clusters"] == 2
        assert ad_b.uns["fissure"]["depth_association"]["source"] == "backed_skipped"
    finally:
        ad_b.file.close()

    # Large non-integer floats (> 60,000) in layers['counts'] must be rejected (no rtol loophole)
    big_float = np.full((160, 8), 65000.25, dtype=np.float32)
    big_float[80:] += 1000.0
    ad_big = ad.AnnData(X=X_pca, layers={"counts": big_float}, obsm={"X_pca": X_pca})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tl.fissure(ad_big, device="cpu")
    assert any(issubclass(w.category, UserWarning) and "layers['counts']" in str(w.message) for w in caught)
    assert ad_big.uns["fissure"]["depth_association"]["source"] == "none"


def test_v080_dc_bypass_weak_contact_exact_without_warning():
    """Verify _dc_bypass preserves exact kappa=1.5 down to w=1e-20 with a heavy dead-end branch."""
    import warnings
    from fissure._stats import _dc_bypass

    for w in (1e-3, 1e-12, 1e-16, 1e-20, 1e-30):
        # Pair (0, 1) linked directly by w and through block 2 by (w, w), plus heavy dead-end 3-4 off block 0
        links = [
            {1: w, 2: w, 3: 1.0},
            {0: w, 2: w},
            {0: w, 1: w},
            {0: 1.0, 4: 1.0},
            {3: 1.0},
        ]
        ext = np.array([2.0 * w + 1.0, 2.0 * w, 2.0 * w, 2.0, 1.0], dtype=np.float64)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            kappa = _dc_bypass(links, 0, 1, ext)
        assert len(caught) == 0, f"Unexpected warning at w={w}: {caught}"
        assert abs(kappa - 1.5) < 1e-12, f"Expected kappa=1.5 at w={w}, got {kappa}"


def test_v080_depth_association_rejects_bool_and_non_numeric_inputs():
    """Diagnostic depth extraction skips bool/categorical/non-real obs and matrices without crashing."""
    import warnings
    from scipy import sparse
    anndata = pytest.importorskip("anndata")
    pd = pytest.importorskip("pandas")

    complex_warn = getattr(getattr(np, "exceptions", np), "ComplexWarning", Warning)
    rng = np.random.default_rng(88)
    X_pca = np.vstack([rng.normal(0.0, 0.3, (40, 4)), rng.normal(6.0, 0.3, (40, 4))]).astype(np.float32)
    idx = [f"c{i}" for i in range(80)]
    valid_counts = np.concatenate([np.full(40, 100.0), np.full(40, 500.0)])

    assert tl._obs_numeric_counts(np.array([], dtype=np.float64), 0) is None

    for bad_col in (
        pd.array(["low", "high"] * 40, dtype="string"),
        pd.Categorical(["low", "high"] * 40),
        pd.Categorical(valid_counts.astype(np.int64)),
        pd.Series([100, 200] * 39 + [100, pd.NA], index=idx, dtype=object),
        pd.Series([True, False] * 40, index=idx, dtype=object),
        pd.Series([100.0] * 79 + [np.complex128(500.0 + 1j)], index=idx, dtype=object),
        np.array([True, False] * 40, dtype=bool),
        pd.array([True, False] * 39 + [True, pd.NA], dtype="boolean"),
        pd.array([100, 200] * 39 + [100, pd.NA], dtype="Int64"),
    ):
        ad_bad = anndata.AnnData(
            X=X_pca.copy(),
            obs=pd.DataFrame({"total_counts": bad_col, "n_counts": valid_counts}, index=idx),
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            tl.fissure(ad_bad, device="cpu")
        assert not any(issubclass(w.category, complex_warn) for w in caught)
        assert ad_bad.uns["fissure"]["depth_association"]["source"] == "obs['n_counts']"

    for good_col in (
        pd.array(valid_counts.astype(np.int64), dtype="Int64"),
        pd.array(valid_counts, dtype="Float64"),
        pd.Series(valid_counts.astype(int).tolist(), index=idx, dtype=object),
    ):
        ad_ok = anndata.AnnData(X=X_pca.copy(), obs=pd.DataFrame({"total_counts": good_col}, index=idx))
        tl.fissure(ad_ok, device="cpu")
        assert ad_ok.uns["fissure"]["depth_association"]["source"] == "obs['total_counts']"

    bool_mat = rng.integers(0, 2, size=(80, 4)).astype(bool)
    cplx_mat = (rng.integers(0, 5, size=(80, 4)) + 1j * rng.integers(1, 3, size=(80, 4))).astype(np.complex128)
    bad_mats = (
        sparse.csr_matrix(bool_mat),
        bool_mat,
        np.full((80, 4), "x", dtype=object),
        np.full((80, 4), "x", dtype="U4"),
        sparse.csr_matrix(cplx_mat),
        cplx_mat,
    )
    for bad_layer in bad_mats:
        ad_lay = anndata.AnnData(X=X_pca.copy(), layers={"counts": bad_layer}, obs=pd.DataFrame(index=idx))
        assert ad_lay.layers["counts"].dtype == bad_layer.dtype
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            tl.fissure(ad_lay, device="cpu")
        assert any(issubclass(w.category, UserWarning) and "layers['counts']" in str(w.message) for w in caught)
        assert ad_lay.uns["fissure"]["depth_association"]["source"] == "none"

    for bad_x in bad_mats:
        ad_x = anndata.AnnData(X=bad_x, obsm={"X_pca": X_pca.copy()}, obs=pd.DataFrame(index=idx))
        assert ad_x.X.dtype == bad_x.dtype
        tl.fissure(ad_x, use_rep="X_pca", device="cpu")
        assert ad_x.uns["fissure"]["depth_association"]["source"] == "none"

def test_v090_local_background_elongated_ray_and_bridged_separation():
    """Verify v0.9.0 local background stays K=1 on 20:1 rays and preserves bridged shifted groups (fails on v0.8.0)."""
    rng = np.random.default_rng(901)
    X_ray = rng.standard_normal((2000, 30)).astype(np.float32)
    X_ray[:, 0] *= 20.0
    assert Fissure(device="cpu").fit(X_ray).n_clusters_ == 1

    # Connected 2-midpoint bridged multi-group stack shifted 80 SD apart (verified n_cc=1):
    # Global centering in v0.8.0 collapses the shifted pair to K=1; local background preserves K=2.
    rng = np.random.default_rng(901)
    gA = np.vstack([
        rng.standard_normal((400, 30)),
        rng.standard_normal((400, 30)) + np.array([6.0] + [0.0] * 29),
    ])
    gB = np.vstack([
        rng.standard_normal((160, 30)),
        rng.standard_normal((160, 30)) + np.array([0.0, 4.5] + [0.0] * 28),
    ])
    gB[:, 0] += 80.0
    m1 = (2.0 / 3.0) * gA[0] + (1.0 / 3.0) * gB[0]
    m2 = (1.0 / 3.0) * gA[0] + (2.0 / 3.0) * gB[0]
    X_br = np.vstack([gA, gB, m1[None, :], m2[None, :]]).astype(np.float32)

    m_br = Fissure(device="cpu").fit(X_br)
    assert m_br.stats_.get("n_components", 1) == 1
    assert len(np.unique(m_br.labels_[: len(gA)])) == 2
    assert len(np.unique(m_br.labels_[len(gA) : len(gA) + len(gB)])) == 2


def test_v090_biconnected_scope_tiny_100_blobs():
    """Verify Tarjan biconnected pilot scope isolates 100 tiny 15-30 cell blobs at 80 SD (fails on v0.8.0)."""
    rng = np.random.default_rng(902)
    blobs = []
    for i in range(100):
        sz = int(rng.integers(15, 31))
        center = np.zeros(50, dtype=np.float32)
        center[i % 50] = 80.0 * (1 if i < 50 else -1)
        blobs.append(center + rng.standard_normal((sz, 50)).astype(np.float32))
    X_blobs = np.vstack(blobs)
    m_blobs = Fissure(device="cpu").fit(X_blobs)
    assert m_blobs.n_clusters_ == 100, f"Expected 100 tiny blobs, got K={m_blobs.n_clusters_}"


def test_v090_directional_scale_discount_identity_sign_and_guards():
    """Verify exact _Moments._shift_radial identity, signed _scale_prediction (0 on contradicting sign), and defensive guards (fails on v0.8.0)."""
    import warnings
    from fissure._stats import _Moments, _scale_prediction

    rng = np.random.default_rng(904)
    # 1. Exact parallel-axis identity for _Moments._shift_radial (<= 1e-12)
    X_a = rng.standard_normal((120, 8))
    X_b = rng.standard_normal((80, 8)) + np.array([2.5] + [0.0] * 7)
    X_ab = np.vstack([X_a, X_b])
    mu_a, mu_b, mu_ab = X_a.mean(0), X_b.mean(0), X_ab.mean(0)
    Xa_c, Xb_c, Xab_c = X_a - mu_a, X_b - mu_b, X_ab - mu_ab
    ra = np.einsum("ij,ij->i", Xa_c, Xa_c)
    rb = np.einsum("ij,ij->i", Xb_c, Xb_c)
    rab = np.einsum("ij,ij->i", Xab_c, Xab_c)
    ma = _Moments(len(X_a), mu_a, Xa_c.T @ Xa_c, radial=Xa_c.T @ (ra - ra.mean()))
    mb = _Moments(len(X_b), mu_b, Xb_c.T @ Xb_c, radial=Xb_c.T @ (rb - rb.mean()))
    mab_ref = Xab_c.T @ (rab - rab.mean())
    mab = ma.join(mb)
    assert np.max(np.abs(mab.radial - mab_ref)) <= 1e-11

    # 2. Signed prediction: positive when aligned, exact 0.0 when contradicting
    d = 6
    delta = np.zeros(d); delta[0] = 2.0
    grad_pos = np.zeros(d); grad_pos[0] = 200.0
    grad_neg = np.zeros(d); grad_neg[0] = -200.0
    scat = 50.0 * np.eye(d)
    blk_l = _Moments(100, np.zeros(d), scat, radial=grad_pos)
    blk_r = _Moments(100, -delta, scat, radial=grad_pos)
    assert _scale_prediction(blk_l, blk_r, 4.0, 1.0, delta) > 0.0
    blk_l_bad = _Moments(100, np.zeros(d), scat, radial=grad_neg)
    blk_r_bad = _Moments(100, -delta, scat, radial=grad_neg)
    assert _scale_prediction(blk_l_bad, blk_r_bad, 4.0, 1.0, delta) == 0.0

    # 3. Direct-caller defensive guards (0 warnings on extreme/degenerate inputs)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        assert _scale_prediction(blk_l, blk_r, 0.0, 1.0, delta) == 0.0
        assert _scale_prediction(blk_l, blk_r, 1.0, -1.0, delta) == 0.0
        assert _scale_prediction(blk_l, blk_r, 2.0, 2.0, delta) == 0.0
        assert _scale_prediction(blk_l, blk_r, 1e-320, 1e-321, delta) == 0.0
        assert np.isfinite(_scale_prediction(blk_l, blk_r, 1e100, 1e99, delta * 1e50))
        empty_b = _Moments(10, np.zeros(0), np.zeros((0, 0)), radial=np.zeros(0))
        assert _scale_prediction(empty_b, empty_b, 2.0, 1.0, np.zeros(0)) == 0.0
    assert len(rec) == 0, f"Unexpected warnings in _scale_prediction: {rec}"


def test_v090_unbiased_voronoi_spread_knn():
    """Verify exact Chan-Welford Voronoi spread tracking (None when N<=65,536, active above CAPACITY; fails on v0.8.0)."""
    from fissure._knn import compute_knn
    from fissure._support import Rows, quadrature

    rng = np.random.default_rng(905)
    # Unpacked N <= 65,536 returns spread=None
    X_small = rng.standard_normal((200, 8)).astype(np.float32)
    sites, owner, count, spread = quadrature(Rows(X_small), "cpu", return_spread=True)
    assert spread is None and len(sites) == 200

    # Unbiased pairwise squared distance ||mu_i - mu_j||^2 + v_i + v_j inside query_knn()
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]], dtype=np.float32)
    sp_vec = np.array([0.25, 0.50, 0.75, 1.00], dtype=np.float64)
    idx, dist = compute_knn(pts, 2, "cpu", spread=sp_vec)
    # Closest non-self neighbor of point 0 is point 1: d2 = 1.0^2 + 0.25 + 0.50 = 1.75
    assert idx[0, 0] == 1
    assert abs(float(dist[0, 0]) ** 2 - 1.75) <= 1e-6


def test_v090_two_state_persistence_and_overflow_guards():
    """Verify 2-state persistence eigenvalue in _Background._eval_overlap at persist<=0 and 1e-320 (fails on v0.8.0)."""
    import math
    from fissure._stats import _Background

    terms = (-4.0, 5.0, 0.2, 0.5, -math.inf, 0.1)
    for persist in (-1.0, 0.0, 1e-320, 1e-12, 0.99):
        val = _Background._eval_overlap(terms, 0.05, persist=persist)
        assert math.isfinite(val), f"Non-finite _eval_overlap at persist={persist}: {val}"
    # Anti-community persist<=0 gives strictly higher (more merge-favorable) support than persist=0.99 when residual>0
    v_anti = _Background._eval_overlap(terms, 0.05, persist=-0.5)
    v_over = _Background._eval_overlap(terms, 0.05, persist=1e-320)
    v_real = _Background._eval_overlap(terms, 0.05, persist=0.99)
    assert v_anti >= v_real and abs(v_anti - v_over) <= 1e-12


def test_v090_parallel_multi_cc_byte_parity_timeout_and_shm_cleanup(monkeypatch):
    """Verify parallel multi-CC parity, sys.frozen skip, boot/timeout fallback, 0 fd growth, and 0 /dev/shm leaks on >=2 MiB interrupt."""
    import os, sys, time
    from fissure import _core

    rng = np.random.default_rng(903)
    parts = []
    for c in range(6):
        center = np.zeros(10, dtype=np.float32)
        center[c] = 80.0
        parts.append(center + rng.standard_normal((900, 10)).astype(np.float32))
    X = np.vstack(parts)

    m_ser = Fissure(device="cpu")._fit_impl(X, _allow_parallel=False)

    # 1. sys.frozen skip falls back cleanly without spawning pool
    _core._shutdown_pool_client()
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    m_frz = Fissure(device="cpu")._fit_impl(X, _allow_parallel=True)
    assert np.array_equal(m_ser.labels_, m_frz.labels_)
    monkeypatch.delattr(sys, "frozen", raising=False)

    # 2. Broken sys.executable falls back cleanly to serial
    for bad_exe in ("/nonexistent/python_binary_fissure_test", None):
        monkeypatch.setattr(_core.sys, "executable", bad_exe)
        m_boot_fb = Fissure(device="cpu")._fit_impl(X, _allow_parallel=True)
        assert np.array_equal(m_ser.labels_, m_boot_fb.labels_)
    monkeypatch.undo()
    _core._shutdown_pool_client()

    # 3. Bounded handshake timeout falls back cleanly if a stalling host ignores -c
    monkeypatch.setattr(_core, "_POOL_HANDSHAKE_TIMEOUT", 0.5)
    orig_popen = _core.subprocess.Popen
    popen_calls = [0]

    def _stalling_popen(*args, **kwargs):
        popen_calls[0] += 1
        return orig_popen([sys.executable, "-c", "import time; time.sleep(30)"], **kwargs)

    monkeypatch.setattr(_core.subprocess, "Popen", _stalling_popen)
    t0 = time.perf_counter()
    m_to = Fissure(device="cpu")._fit_impl(X, _allow_parallel=True)
    dt = time.perf_counter() - t0
    monkeypatch.undo()
    _core._shutdown_pool_client()
    assert popen_calls[0] >= 1
    assert dt < 8.0, f"Handshake timeout took too long: {dt:.2f}s"
    assert np.array_equal(m_ser.labels_, m_to.labels_)

    # 4. Byte-exact parallel parity + 0 fd growth after first-fit persistent socketpair + 0 /dev/shm leak
    m_par1 = Fissure(device="cpu")._fit_impl(X, _allow_parallel=True)
    assert np.array_equal(m_ser.labels_, m_par1.labels_)
    assert np.array_equal(m_ser.linkage_, m_par1.linkage_)
    for k in (1, 2, 4, m_ser.n_clusters_, m_ser.stats_["n_candidates"]):
        assert np.array_equal(m_ser.cut(k), m_par1.cut(k))
    p_s, n_s = m_ser.predict_proba(X[:100])
    p_p, n_p = m_par1.predict_proba(X[:100])
    assert np.array_equal(p_s, p_p) and np.array_equal(n_s, n_p)

    fds_before = len(os.listdir("/proc/self/fd")) if os.path.isdir("/proc/self/fd") else 0
    shm_before = set(os.listdir("/dev/shm")) if os.path.isdir("/dev/shm") else set()
    m_par2 = Fissure(device="cpu")._fit_impl(X, _allow_parallel=True)
    assert np.array_equal(m_ser.labels_, m_par2.labels_)
    fds_after = len(os.listdir("/proc/self/fd")) if os.path.isdir("/proc/self/fd") else 0
    shm_after = set(os.listdir("/dev/shm")) if os.path.isdir("/dev/shm") else set()
    assert fds_after <= fds_before, f"FD leak after warmup: {fds_before} -> {fds_after}"
    assert shm_after == shm_before, f"SHM leak: {shm_after - shm_before}"

    # 5. Interrupt AFTER _pack_shm on >= 2 MiB component (4 x 15,000 x 40 float32 = 2.4 MiB each)
    big_parts = []
    for c in range(4):
        center = np.zeros(40, dtype=np.float32)
        center[c] = 80.0
        big_parts.append(center + rng.standard_normal((15000, 40)).astype(np.float32))
    X_big = np.vstack(big_parts)

    orig_send = _core._send_frame
    calls = [0]

    def _boom_on_task(*args, **kwargs):
        calls[0] += 1
        if calls[0] == 2:
            raise KeyboardInterrupt("simulated post-pack_shm interrupt")
        return orig_send(*args, **kwargs)

    monkeypatch.setattr(_core, "_send_frame", _boom_on_task)
    try:
        try:
            Fissure(device="cpu")._fit_impl(X_big, _allow_parallel=True)
        except KeyboardInterrupt:
            pass
    finally:
        monkeypatch.setattr(_core, "_send_frame", orig_send)
        _core._shutdown_pool_client()
    assert calls[0] >= 2, "Interrupt did not reach task dispatch after _pack_shm"
    shm_post_int = set(os.listdir("/dev/shm")) if os.path.isdir("/dev/shm") else set()
    assert shm_post_int == shm_before, f"SHM leak after >=2 MiB interrupt: {shm_post_int - shm_before}"


def test_v090_packed_reference_predict_novelty_calibration():
    """Verify frozen prediction radii on packed references (>65,536 rows) match raw Euclidean distances (fails on spread-inflated frozen radii)."""
    from fissure._knn import compute_knn
    from fissure._scope import contacts
    from fissure._graph import _width

    rng = np.random.default_rng(906)
    sites = rng.standard_normal((250, 12)).astype(np.float32)
    spread = np.full(len(sites), 4.0, dtype=np.float64)
    _, dist_sp, _, _, _, _, frozen = contacts(sites, "cpu", 12, _width, spread=spread)
    _, dist_raw = compute_knn(sites, frozen.shape[1], "cpu", spread=None)
    assert float(np.median(dist_sp[:, 0])) > float(np.median(dist_raw[:, 0])) + 1.0
    np.testing.assert_allclose(frozen, dist_raw, rtol=0.0, atol=1e-12)
