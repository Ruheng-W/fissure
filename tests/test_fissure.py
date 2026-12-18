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


def test_paris_nn_chain_matches_brute_force_greedy():
    """Nearest-Neighbor Chain reproduces exact global-max Paris modularity-resolution merge heights."""
    import scipy.sparse as sp
    from fissure._graph import _paris_nn_chain_nb

    rng = np.random.default_rng(123)
    n = 60
    M = rng.uniform(0.0, 1.0, (n, n)) * (rng.uniform(0.0, 1.0, (n, n)) < 0.2)
    M = 0.5 * (M + M.T)
    np.fill_diagonal(M, 0.0)
    W = sp.csr_matrix(M)
    vol = np.asarray(W.sum(axis=1)).ravel()
    _, _, rs, _ = _paris_nn_chain_nb(n, W.indptr, W.indices, W.data, vol)

    # Brute-force reference
    A = M.copy()
    v_ref = vol.copy()
    act = np.ones(n, dtype=bool)
    ref_sc = []
    while True:
        best_s = -1.0
        bi = bj = -1
        for i in range(n):
            if not act[i] or v_ref[i] <= 0.0:
                continue
            for j in range(i + 1, n):
                if not act[j] or v_ref[j] <= 0.0 or A[i, j] <= 0.0:
                    continue
                sc = A[i, j] / (v_ref[i] * v_ref[j])
                if sc > best_s:
                    best_s, bi, bj = sc, i, j
        if best_s <= 0.0:
            break
        ref_sc.append(best_s)
        A[bi] += A[bj]
        A[:, bi] += A[:, bj]
        A[bi, bi] = 0.0
        v_ref[bi] += v_ref[bj]
        act[bj] = False

    assert len(rs) == len(ref_sc)
    rs_s = np.sort(rs)[::-1]
    rf_s = np.sort(ref_sc)[::-1]
    assert np.allclose(rs_s, rf_s, rtol=1e-12, atol=1e-15)


def test_bidir_dijkstra_absorbed_edge_cost_no_cycle():
    """Floating-point-absorbed edge costs (du + c == du) cannot create equal-distance parent cycles."""
    import scipy.sparse as sp
    from fissure._stats import GeodesicWorkspace, _bidir_dijkstra_sub_nb

    G = sp.csr_matrix(
        (
            np.array([2.0, 2.0, 1e-17, 1e-17, 2.0, 2.0, 2.0, 2.0], dtype=np.float64),
            (np.array([4, 3, 3, 2, 2, 1, 1, 0]), np.array([3, 4, 2, 3, 1, 2, 0, 1])),
        ),
        shape=(5, 5),
    )
    ws = GeodesicWorkspace(5, G.nnz)
    p1 = _bidir_dijkstra_sub_nb(
        4, 0, np.array([4, 3, 2], dtype=np.int32), np.array([1, 0], dtype=np.int32),
        G.indptr.astype(np.int32), G.indices.astype(np.int32), G.data,
        ws.sub_stamp, ws.dist_f, ws.dist_b, ws.par_f, ws.par_b,
        ws.stamp_f, ws.stamp_b, ws.hk_f, ws.hv_f, ws.hk_b, ws.hv_b, ws.stamp_arr,
    )
    assert p1.tolist() == [4, 3, 2, 1, 0]

    p2 = _bidir_dijkstra_sub_nb(
        0, 4, np.array([0, 1], dtype=np.int32), np.array([2, 3, 4], dtype=np.int32),
        G.indptr.astype(np.int32), G.indices.astype(np.int32), G.data,
        ws.sub_stamp, ws.dist_f, ws.dist_b, ws.par_f, ws.par_b,
        ws.stamp_f, ws.stamp_b, ws.hk_f, ws.hv_f, ws.hk_b, ws.hv_b, ws.stamp_arr,
    )
    assert p2.tolist() == [0, 1, 2, 3, 4]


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


def test_cpu_voronoi_coarsen_bounded_memory_and_exact_lloyd():
    """CPU megascale Voronoi coarsening stays memory-bounded (Python/NumPy heap) and matches exact Lloyd assignments."""
    import tracemalloc
    from scipy.spatial.distance import cdist
    from fissure._core import _megascale_voronoi_coarsen

    # 1. Exact 2-pass Lloyd + final assignment parity against brute-force float64 cdist
    rng = np.random.default_rng(123)
    X_small = rng.standard_normal((500, 8)).astype(np.float32)
    M = 16
    cents_got, inv_got = _megascale_voronoi_coarsen(X_small, n_micro=M, device="cpu")

    seed_idx = np.linspace(0, len(X_small) - 1, M, dtype=np.int64)
    cents_ref = X_small[seed_idx].astype(np.float64).copy()
    for _ in range(2):
        lbl = np.argmin(cdist(X_small.astype(np.float64), cents_ref), axis=1)
        for j in range(M):
            mask = lbl == j
            if np.any(mask):
                cents_ref[j] = X_small[mask].astype(np.float64).mean(axis=0)
    lbl_ref = np.argmin(cdist(X_small.astype(np.float64), cents_ref), axis=1)
    uniq_ref, inv_ref = np.unique(lbl_ref, return_inverse=True)
    assert np.array_equal(inv_got, inv_ref)
    assert np.allclose(cents_got, cents_ref[uniq_ref].astype(np.float32), rtol=1e-5, atol=1e-5)

    # 2. Bounded Python/NumPy heap: (16384, 8) against M=4096 stays well below 128 MiB (main allocated ~1,074 MB)
    X_mem = np.random.default_rng(0).standard_normal((16384, 8)).astype(np.float32)
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()
    base_bytes, _ = tracemalloc.get_traced_memory()
    try:
        c_mem, inv_mem = _megascale_voronoi_coarsen(X_mem, n_micro=4096, device="cpu")
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()
    assert len(c_mem) > 0 and len(inv_mem) == len(X_mem)
    assert (peak_bytes - base_bytes) < 128 * 1024 * 1024, (
        f"Peak traced memory delta too high: {(peak_bytes - base_bytes) / 1e6:.1f} MB"
    )
